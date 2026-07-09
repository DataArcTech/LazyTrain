#!/usr/bin/env python
"""Evaluate MetaMathQA exact-match accuracy on the held-out test split."""

import argparse
import json
import logging
import math
import os
import re
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Run generation-based MetaMathQA EM evaluation")
    parser.add_argument("--model", required=True, help="HF model/checkpoint directory")
    parser.add_argument("--dataset", required=True, help="HF Arrow dataset directory for test split")
    parser.add_argument("--query-field", default="query")
    parser.add_argument("--response-field", default="response")
    parser.add_argument("--template", default="qwen3_5_nothink")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke tests")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--output-jsonl", default="")
    parser.add_argument("--metrics-json", default="")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "LazyTrain"))
    parser.add_argument("--wandb-name", default="qwen3.6-27b-metamathqa-test-em")
    parser.add_argument("--wandb-group", default="")
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def render_qwen_prompt(query, system_prompt="", template="qwen3_5_nothink", enable_thinking=False):
    parts = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n")
    if template in {"qwen3_5", "qwen3_6"} and not enable_thinking:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


def render_prompt(query, tokenizer, system_prompt="", template="qwen3_5_nothink", enable_thinking=False):
    if template in {"qwen3_5", "qwen3_5_nothink", "qwen3_6"}:
        return render_qwen_prompt(query, system_prompt, template, enable_thinking)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": query})
    kwargs = {"add_generation_prompt": True}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)


def _last_regex_group(pattern, text):
    matches = list(re.finditer(pattern, text, flags=re.IGNORECASE | re.DOTALL))
    if not matches:
        return ""
    return matches[-1].group(1).strip()


def _extract_boxed(text):
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return matches[-1].strip() if matches else ""


def extract_final_answer(text):
    if text is None:
        return ""
    text = str(text)
    text = re.split(r"<\|im_end\|>|<\|endoftext\|>|</s>", text)[0]
    if "</think>" in text:
        text = text.split("</think>")[-1]

    boxed = _extract_boxed(text)
    if boxed:
        return boxed

    answer = _last_regex_group(r"####\s*([^\n\r]+)", text)
    if answer:
        return answer

    answer = _last_regex_group(r"(?:the\s+)?answer\s+is\s*:?\s*([^\n\r]+)", text)
    if answer:
        return answer

    nonempty = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not nonempty:
        return ""
    return nonempty[-1]


def normalize_answer(answer):
    answer = extract_final_answer(answer)
    answer = answer.strip()
    answer = re.sub(r"^[:：=\-\s]+", "", answer)
    answer = answer.replace("$", "")
    answer = answer.replace("\\(", "").replace("\\)", "")
    answer = answer.replace("\\[", "").replace("\\]", "")
    answer = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", answer)
    answer = re.sub(r"[\s。．.]+$", "", answer)
    answer = re.sub(r"\s+", "", answer)
    return answer.lower()


def init_wandb(args, total_samples):
    if args.no_wandb:
        return None
    try:
        import wandb
    except ImportError:
        logger.warning("wandb is not installed; skipping W&B logging")
        return None

    api_key = os.environ.get("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key, relogin=True)

    return wandb.init(
        project=args.wandb_project,
        name=args.wandb_name,
        group=args.wandb_group or None,
        job_type="eval",
        config={
            "model": args.model,
            "dataset": args.dataset,
            "batch_size": args.batch_size,
            "max_seq_len": args.max_seq_len,
            "max_new_tokens": args.max_new_tokens,
            "limit": args.limit,
            "template": args.template,
            "total_samples": total_samples,
        },
    )


def batched_indices(total, batch_size):
    for start in range(0, total, batch_size):
        yield start, min(start + batch_size, total)


def main():
    args = parse_args()
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    dataset = load_from_disk(args.dataset)
    total = len(dataset)
    if args.limit and args.limit > 0:
        total = min(total, args.limit)
    logger.info("Loaded test dataset: %d samples", total)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading model: %s", args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    )
    model.eval()

    eos_ids = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(tokenizer.eos_token_id)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)
    eos_token_id = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)

    out_f = None
    if args.output_jsonl:
        out_path = Path(args.output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_f = open(out_path, "w", buffering=1)

    wandb_run = init_wandb(args, total)
    start_time = time.time()
    correct_norm = 0
    correct_strict = 0
    missing_pred = 0
    seen = 0

    max_prompt_len = args.max_seq_len - args.max_new_tokens
    if max_prompt_len <= 0:
        raise ValueError("max_seq_len must be larger than max_new_tokens")

    with torch.inference_mode():
        for start, end in batched_indices(total, args.batch_size):
            rows = [dataset[i] for i in range(start, end)]
            prompts = [
                render_prompt(
                    row[args.query_field],
                    tokenizer,
                    system_prompt=args.system_prompt,
                    template=args.template,
                    enable_thinking=args.enable_thinking,
                )
                for row in rows
            ]
            encoded = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=max_prompt_len,
                return_tensors="pt",
                add_special_tokens=False,
            )
            encoded = {k: v.to(model.device) for k, v in encoded.items()}

            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_token_id,
            )
            prompt_width = encoded["input_ids"].shape[1]
            new_tokens = generated[:, prompt_width:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=False)

            for offset, (row, prediction) in enumerate(zip(rows, decoded)):
                idx = start + offset
                ref_answer = extract_final_answer(row[args.response_field])
                pred_answer = extract_final_answer(prediction)
                ref_norm = normalize_answer(ref_answer)
                pred_norm = normalize_answer(pred_answer)
                strict_ok = pred_answer.strip() == ref_answer.strip()
                norm_ok = pred_norm == ref_norm and ref_norm != ""

                seen += 1
                correct_strict += int(strict_ok)
                correct_norm += int(norm_ok)
                missing_pred += int(pred_norm == "")

                if out_f is not None:
                    out_f.write(json.dumps({
                        "idx": idx,
                        "type": row.get("type", ""),
                        "reference_answer": ref_answer,
                        "prediction_answer": pred_answer,
                        "reference_norm": ref_norm,
                        "prediction_norm": pred_norm,
                        "strict_correct": strict_ok,
                        "correct": norm_ok,
                        "prediction": prediction,
                    }, ensure_ascii=False) + "\n")

            if seen % args.log_every == 0 or seen == total:
                elapsed = time.time() - start_time
                em = correct_norm / seen if seen else math.nan
                strict_em = correct_strict / seen if seen else math.nan
                logger.info(
                    "EM progress %d/%d | em=%.4f | strict=%.4f | samples/s=%.2f",
                    seen,
                    total,
                    em,
                    strict_em,
                    seen / elapsed if elapsed > 0 else 0.0,
                )
                if wandb_run is not None:
                    wandb_run.log({
                        "test/em": em,
                        "test/strict_em": strict_em,
                        "test/samples": seen,
                        "test/missing_prediction": missing_pred,
                        "test/samples_per_sec": seen / elapsed if elapsed > 0 else 0.0,
                    }, step=seen)

    elapsed = time.time() - start_time
    metrics = {
        "model": args.model,
        "dataset": args.dataset,
        "samples": seen,
        "correct": correct_norm,
        "strict_correct": correct_strict,
        "em": correct_norm / seen if seen else math.nan,
        "strict_em": correct_strict / seen if seen else math.nan,
        "missing_prediction": missing_pred,
        "elapsed_sec": elapsed,
        "samples_per_sec": seen / elapsed if elapsed > 0 else 0.0,
    }
    logger.info("Final test EM: %.6f (%d/%d)", metrics["em"], correct_norm, seen)

    if args.metrics_json:
        metrics_path = Path(args.metrics_json)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2, sort_keys=True)

    if wandb_run is not None:
        wandb_run.summary["test_em"] = metrics["em"]
        wandb_run.summary["test_strict_em"] = metrics["strict_em"]
        wandb_run.summary["test_samples"] = seen
        wandb_run.summary["test_elapsed_sec"] = elapsed
        wandb_run.finish()

    if out_f is not None:
        out_f.close()


if __name__ == "__main__":
    main()
