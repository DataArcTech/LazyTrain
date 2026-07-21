"""
MegaTrain Training Script — Universal Single-GPU Large Model Training

Supports any HuggingFace decoder-only model: Llama 2/3/4, Qwen 2/3/3.5,
Mistral, DeepSeek, Phi, Gemma, and more.

Usage:
    # Train with YAML config
    python examples/train.py --config examples/configs/qwen_7b.yaml

    # Train with config + overrides
    python examples/train.py --config examples/configs/llama3_8b.yaml --batch-size 64 --num-steps 500
"""

import logging
import time
import os
import argparse
import json
import math
import psutil
import random
import shutil
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, AutoProcessor
try:
    from transformers import AutoModelForImageTextToText
    HAS_VLM_CLASS = True
except ImportError:
    HAS_VLM_CLASS = False

from infinity import CPUMasterModel, ChatDataset, collate_fn
from infinity.config import (
    CPUMasterConfig,
    get_fast_grad_clip_enabled,
    get_num_workers,
    get_optimizer_8bit_fraction,
    get_optimizer_type,
    load_training_config,
    load_yaml_config,
)
from infinity.optimizer_8bit import (
    CPUAdamW8bit,
    DEFAULT_8BIT_BLOCK_SIZE,
    HybridCPUAdamW8bit,
)

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# Try to import DeepSpeed CPUAdam
try:
    from deepspeed.ops.adam import DeepSpeedCPUAdam
    CPU_ADAM_AVAILABLE = True
    logger.info("DeepSpeed CPUAdam available (5-7x faster than PyTorch AdamW)!")
except ImportError:
    CPU_ADAM_AVAILABLE = False
    logger.info("DeepSpeed CPUAdam not available, using PyTorch AdamW")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train large language models with CPU-backed parameters")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML configuration file")
    parser.add_argument("--model-name", type=str, default=None,
                        help="Override model name from config")
    parser.add_argument("--dataset-path", type=str, default=None,
                        help="Override dataset path from config")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="Dataset name from dataset_info.json")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size from config")
    parser.add_argument("--max-seq-len", type=int, default=None,
                        help="Override max sequence length from config")
    parser.add_argument("--num-steps", type=int, default=None,
                        help="Override number of training steps from config")
    parser.add_argument("--devices", type=str, default=None,
                        help="Comma-separated GPU device IDs (e.g., '0,1,2,3')")
    return parser.parse_args()


def init_wandb(yaml_config, config_path, config):
    """Initialize W&B from YAML/env without storing secrets in config files."""
    yaml_config = yaml_config or {}
    wandb_cfg = {}
    logging_wandb = yaml_config.get("logging", {}).get("wandb", {})
    if isinstance(logging_wandb, dict):
        wandb_cfg.update(logging_wandb)
    top_level_wandb = yaml_config.get("wandb", {})
    if isinstance(top_level_wandb, dict):
        wandb_cfg.update(top_level_wandb)

    if not wandb_cfg.get("enabled", False):
        return None

    try:
        import wandb
    except ImportError:
        logger.warning("W&B logging requested but wandb is not installed")
        return None

    api_key = os.environ.get("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key, relogin=True)
    else:
        logger.warning("W&B logging requested but WANDB_API_KEY is not set")

    project = wandb_cfg.get("project") or os.environ.get("WANDB_PROJECT") or "LazyTrain"
    name = wandb_cfg.get("name") or os.environ.get("WANDB_NAME")
    entity = wandb_cfg.get("entity") or os.environ.get("WANDB_ENTITY")
    mode = wandb_cfg.get("mode") or os.environ.get("WANDB_MODE")
    tags = wandb_cfg.get("tags")

    run_config = {
        "config_path": config_path,
        "model_name": config.model_name,
        "dataset_path": config.dataset_path,
        "dataset_name": config.dataset_name,
        "eval_dataset_path": config.eval_dataset_path,
        "eval_interval_steps": config.eval_interval_steps,
        "eval_interval_epoch_fraction": config.eval_interval_epoch_fraction,
        "eval_batch_size": config.eval_batch_size,
        "eval_max_batches": config.eval_max_batches,
        "eval_sample_size": config.eval_sample_size,
        "eval_initial": config.eval_initial,
        "eval_initial_sample_fraction": config.eval_initial_sample_fraction,
        "eval_seed": config.eval_seed,
        "batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "max_seq_len": config.max_seq_len,
        "num_steps": config.num_steps,
        "learning_rate": config.learning_rate,
        "max_grad_norm": config.max_grad_norm,
        "skip_nonfinite_grad": config.skip_nonfinite_grad,
        "nonfinite_grad_abort_after": config.nonfinite_grad_abort_after,
        "attn_implementation": config.attn_implementation,
        "devices": config.devices,
        "template": config.template,
        "enable_thinking": config.enable_thinking,
        "lazy_schedule_path": config.lazy_schedule_path,
        "lazy_zero_waste_recompute": config.lazy_zero_waste_recompute,
        "lazy_nvme_offload_dir": config.lazy_nvme_offload_dir,
        "lazy_nvme_mode": config.lazy_nvme_mode,
        "lazy_nvme_prefetch_distance": config.lazy_nvme_prefetch_distance,
        "yaml": yaml_config,
    }

    logger.info(f"Initializing W&B run: project={project}, name={name}")
    return wandb.init(
        project=project,
        name=name,
        entity=entity,
        mode=mode,
        tags=tags,
        config=run_config,
    )


def init_metrics_jsonl(yaml_config):
    logging_cfg = (yaml_config or {}).get("logging", {})
    metrics_path = (
        os.environ.get("MEGATRAIN_METRICS_JSONL")
        or logging_cfg.get("metrics_jsonl")
        or (yaml_config or {}).get("metrics_jsonl")
    )
    if not metrics_path:
        return None, None

    metrics_path = os.path.expandvars(os.path.expanduser(metrics_path))
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    logger.info(f"Writing step metrics JSONL to {metrics_path}")
    return open(metrics_path, "a", buffering=1), metrics_path


def get_final_model_dir(yaml_config):
    output_cfg = (yaml_config or {}).get("output", {})
    return os.environ.get("MEGATRAIN_FINAL_MODEL_DIR") or output_cfg.get("final_model_dir", "")


def apply_env_runtime_overrides(config):
    """Apply runner-provided runtime paths after YAML and CLI parsing."""
    lazy_schedule_path = (
        os.environ.get("MEGATRAIN_LAZY_SCHEDULE_PATH")
        or os.environ.get("SCHEDULE")
    )
    if lazy_schedule_path:
        config.lazy_schedule_path = lazy_schedule_path

    lazy_nvme_offload_dir = (
        os.environ.get("MEGATRAIN_LAZY_NVME_OFFLOAD_DIR")
        or os.environ.get("NVME_OFFLOAD_DIR")
    )
    if lazy_nvme_offload_dir:
        config.lazy_nvme_offload_dir = lazy_nvme_offload_dir

    lazy_nvme_prefetch_distance = os.environ.get("MEGATRAIN_LAZY_NVME_PREFETCH_DISTANCE")
    if lazy_nvme_prefetch_distance is not None:
        config.lazy_nvme_prefetch_distance = max(0, int(lazy_nvme_prefetch_distance))

    return config


def should_save_final_model(yaml_config, final_model_dir):
    output_cfg = (yaml_config or {}).get("output", {})
    return bool(output_cfg.get("save_final_model", False))


def get_optimizer_block_size(yaml_config):
    optimizer_cfg = (yaml_config or {}).get("optimizer", {})
    return int(optimizer_cfg.get("block_size", DEFAULT_8BIT_BLOCK_SIZE))


def sanitize_for_json(value):
    """Convert NaN/Inf floats to None so metrics JSONL stays strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    return value


def _load_reference_weight_keys(model_name):
    model_dir = Path(model_name)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path, "r") as f:
            return set(json.load(f).get("weight_map", {}).keys())
    return set()


def _infer_language_prefix(reference_keys):
    embed_suffix = "embed_tokens.weight"
    for key in sorted(reference_keys):
        if key.endswith(embed_suffix):
            return key[: -len(embed_suffix)]
    return "model.embed_tokens.".removesuffix("embed_tokens.")


def _infer_lm_head_prefix(reference_keys):
    for key in sorted(reference_keys):
        if key.endswith("lm_head.weight") and ".layers." not in key:
            return key[: -len("weight")]
    return "lm_head."


def _infer_prefix_from_reference(reference_keys, state_names, fallback):
    state_names = [name for name in state_names if name]
    if not reference_keys or not state_names:
        return fallback

    for name in state_names:
        matches = [key[: -len(name)] for key in reference_keys if key.endswith(name)]
        if len(matches) == 1:
            return matches[0]

    # Choose the prefix that covers the largest number of state dict entries.
    prefix_counts = {}
    for name in state_names[:32]:
        for key in reference_keys:
            if key.endswith(name):
                prefix = key[: -len(name)]
                prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
    if prefix_counts:
        return max(prefix_counts.items(), key=lambda kv: kv[1])[0]
    return fallback


def _tensor_for_save(tensor):
    tensor = tensor.detach().cpu()
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _add_prefixed_state_dict(target, module, prefix):
    if module is None:
        return
    for name, tensor in module.state_dict().items():
        target[prefix + name] = _tensor_for_save(tensor)


def save_cpu_master_pretrained(model, tokenizer, source_model_dir, output_dir, metadata=None):
    """Export the CPU-master modules as a HuggingFace-compatible safetensors checkpoint."""
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise ImportError("safetensors is required to export the final model") from exc

    source_model_dir = Path(source_model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if source_model_dir.is_dir():
        for item in source_model_dir.iterdir():
            if not item.is_file():
                continue
            if item.suffix in {".safetensors", ".bin"}:
                continue
            if item.name.endswith(".index.json"):
                continue
            shutil.copy2(item, output_dir / item.name)

    tokenizer.save_pretrained(output_dir)

    reference_keys = _load_reference_weight_keys(source_model_dir)
    language_prefix = _infer_language_prefix(reference_keys)
    lm_head_prefix = _infer_lm_head_prefix(reference_keys)

    state = {}
    _add_prefixed_state_dict(state, model.embedding, language_prefix + "embed_tokens.")
    for layer_idx, layer in enumerate(model.cpu_layers):
        _add_prefixed_state_dict(state, layer, f"{language_prefix}layers.{layer_idx}.")
    if model.norm is not None:
        _add_prefixed_state_dict(state, model.norm, language_prefix + "norm.")
    _add_prefixed_state_dict(state, model.lm_head, lm_head_prefix)

    if getattr(model, "vision_encoder", None) is not None:
        vision_state_names = list(model.vision_encoder.state_dict().keys())
        vision_prefix = _infer_prefix_from_reference(reference_keys, vision_state_names, "model.visual.")
        _add_prefixed_state_dict(state, model.vision_encoder, vision_prefix)

    if getattr(model, "projector", None) is not None:
        projector_state_names = list(model.projector.state_dict().keys())
        projector_prefix = _infer_prefix_from_reference(
            reference_keys,
            projector_state_names,
            "model.visual.merger.",
        )
        for name, tensor in model.projector.state_dict().items():
            key = projector_prefix + name
            if key not in state:
                state[key] = _tensor_for_save(tensor)

    if reference_keys:
        missing = sorted(reference_keys - set(state.keys()))
        extra = sorted(set(state.keys()) - reference_keys)
        if missing:
            logger.warning(
                "Final checkpoint export missing %d keys from reference index; first keys: %s",
                len(missing),
                missing[:10],
            )
        if extra:
            logger.warning(
                "Final checkpoint export has %d keys not in reference index; first keys: %s",
                len(extra),
                extra[:10],
            )

    weights_path = output_dir / "model.safetensors"
    logger.info("Saving final HF checkpoint to %s (%d tensors)", weights_path, len(state))
    save_file(state, str(weights_path), metadata={"format": "pt"})

    export_meta = {
        "source_model_dir": str(source_model_dir),
        "num_tensors": len(state),
        "metadata": metadata or {},
    }
    with open(output_dir / "megatrain_export.json", "w") as f:
        json.dump(export_meta, f, indent=2, sort_keys=True)

    logger.info("Final checkpoint export complete: %s", output_dir)


def iter_optimizer_named_parameters(model):
    """Yield the same deduplicated parameter set used by CPUMasterModel.get_parameters."""
    seen = set()

    def yield_module(prefix, module):
        if module is None:
            return
        for name, param in module.named_parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            yield f"{prefix}.{name}", param

    if getattr(model, "is_vlm", False) and getattr(model, "projector", None) is not None:
        yield from yield_module("projector", model.projector)

    yield from yield_module("embedding", model.embedding)

    for layer_idx, layer in enumerate(model.cpu_layers):
        yield from yield_module(f"layers.{layer_idx}", layer)

    yield from yield_module("norm", model.norm)
    yield from yield_module("lm_head", model.lm_head)


def stable_clip_grad_norm_(named_parameters, max_norm, max_bad_summaries=8):
    """Compute and clip CPU bf16 gradients with FP32 norms.

    torch.nn.utils.clip_grad_norm_ can report NaN on very large bf16 CPU parameter
    sets. This version accumulates per-parameter FP32 norms in Python doubles and
    only clips when the resulting global norm is finite.
    """
    params_with_grads = [
        (name, param) for name, param in named_parameters if param.grad is not None
    ]
    if not params_with_grads:
        return 0.0, []

    total_sq_norm = 0.0
    bad_summaries = []

    for name, param in params_with_grads:
        grad = param.grad.detach()
        grad_norm = torch.linalg.vector_norm(grad, ord=2, dtype=torch.float32)
        grad_norm_value = float(grad_norm.item())
        if math.isfinite(grad_norm_value):
            total_sq_norm += grad_norm_value * grad_norm_value
        elif len(bad_summaries) < max_bad_summaries:
            bad_summaries.append(
                f"{name}: norm={grad_norm_value}, shape={tuple(param.shape)}, dtype={grad.dtype}"
            )

    total_norm = math.sqrt(total_sq_norm) if not bad_summaries else float("nan")
    if not math.isfinite(total_norm):
        return total_norm, bad_summaries

    if max_norm is not None and max_norm > 0:
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for _, param in params_with_grads:
                param.grad.detach().mul_(clip_coef)

    return total_norm, bad_summaries


def fast_clip_grad_norm_(named_parameters, max_norm, max_bad_summaries=8):
    """Faster CPU grad clipping using foreach kernels when gradients are finite."""
    params_with_grads = [
        (name, param) for name, param in named_parameters if param.grad is not None
    ]
    if not params_with_grads:
        return 0.0, []
    if not hasattr(torch, "_foreach_norm") or not hasattr(torch, "_foreach_mul_"):
        return stable_clip_grad_norm_(
            params_with_grads,
            max_norm,
            max_bad_summaries=max_bad_summaries,
        )

    grads = [param.grad.detach() for _, param in params_with_grads]
    try:
        per_grad_norms = torch._foreach_norm(grads, 2)
        total_norm_tensor = torch.linalg.vector_norm(
            torch.stack([norm.to(dtype=torch.float32) for norm in per_grad_norms]),
            ord=2,
            dtype=torch.float32,
        )
        total_norm = float(total_norm_tensor.item())
    except RuntimeError:
        return stable_clip_grad_norm_(
            params_with_grads,
            max_norm,
            max_bad_summaries=max_bad_summaries,
        )

    if not math.isfinite(total_norm):
        _, bad_summaries = stable_clip_grad_norm_(
            params_with_grads,
            None,
            max_bad_summaries=max_bad_summaries,
        )
        return total_norm, bad_summaries

    if max_norm is not None and max_norm > 0:
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            torch._foreach_mul_(grads, float(clip_coef))

    return total_norm, []


def run_eval(model, dataloader, config, is_vlm, step, wandb_run, metrics_file, run_start_time):
    eval_start = time.perf_counter()
    total_loss_sum = 0.0
    total_valid_tokens = 0
    total_tokens = 0
    total_samples = 0
    forward_times = []
    loss_times = []

    for batch_idx, batch in enumerate(dataloader):
        if config.eval_max_batches and batch_idx >= config.eval_max_batches:
            break

        fwd_kwargs = {}
        if is_vlm and "pixel_values" in batch:
            fwd_kwargs["pixel_values"] = batch["pixel_values"]
            for k in batch:
                if k not in ("input_ids", "attention_mask", "labels", "pixel_values", "prompt_length"):
                    fwd_kwargs[k] = batch[k]

        loss_val, n_tokens, valid_tokens, timing = model.forward_loss(
            batch["input_ids"], batch["attention_mask"], batch["labels"], **fwd_kwargs
        )
        if valid_tokens > 0 and math.isfinite(float(loss_val)):
            total_loss_sum += loss_val * valid_tokens
            total_valid_tokens += valid_tokens
        total_tokens += n_tokens
        total_samples += batch["input_ids"].shape[0]
        forward_times.append(timing.get("forward", 0.0))
        loss_times.append(timing.get("loss", 0.0))

    eval_time = time.perf_counter() - eval_start
    eval_loss = total_loss_sum / total_valid_tokens if total_valid_tokens else float("nan")
    eval_ppl = math.exp(eval_loss) if math.isfinite(eval_loss) and eval_loss < 50 else float("inf")
    samples_per_sec = total_samples / eval_time if eval_time > 0 else 0.0
    tokens_per_sec = total_tokens / eval_time if eval_time > 0 else 0.0

    metrics = {
        "timestamp": time.time(),
        "elapsed_sec": time.time() - run_start_time,
        "phase": "eval",
        "step": step,
        "num_steps": config.num_steps,
        "eval_dataset": config.eval_dataset_path,
        "eval_loss": eval_loss,
        "eval_ppl": eval_ppl,
        "eval_samples": total_samples,
        "eval_tokens_reported": total_tokens,
        "eval_valid_tokens": total_valid_tokens,
        "eval_time_sec": eval_time,
        "eval_samples_per_sec": samples_per_sec,
        "eval_tokens_per_sec": tokens_per_sec,
        "eval_forward_sec_avg": sum(forward_times) / len(forward_times) if forward_times else 0.0,
        "eval_loss_sec_avg": sum(loss_times) / len(loss_times) if loss_times else 0.0,
    }
    if metrics_file is not None:
        metrics_file.write(json.dumps(sanitize_for_json(metrics), sort_keys=True, allow_nan=False) + "\n")

    if wandb_run is not None:
        wandb_metrics = {
            "eval/loss": eval_loss,
            "eval_loss": eval_loss,
            "eval/ppl": eval_ppl,
            "eval/samples": total_samples,
            "eval/tokens": total_tokens,
            "eval/valid_tokens": total_valid_tokens,
            "eval/time_sec": eval_time,
            "eval/samples_per_sec": samples_per_sec,
            "eval/tokens_per_sec": tokens_per_sec,
            "time/eval_forward_sec_avg": metrics["eval_forward_sec_avg"],
            "time/eval_loss_sec_avg": metrics["eval_loss_sec_avg"],
        }
        wandb_metrics = {
            k: v for k, v in wandb_metrics.items()
            if not (isinstance(v, float) and not math.isfinite(v)) and v is not None
        }
        wandb_run.log(wandb_metrics, step=step)

    logger.info(
        f"Eval at step {step}/{config.num_steps} | Loss {eval_loss:.4f} | "
        f"PPL {eval_ppl:.2f} | Samples {total_samples} | Time {eval_time:.2f}s"
    )
    return metrics


def sample_eval_dataset(dataset, sample_size=0, sample_fraction=0.0, seed=42, label="Eval"):
    total_samples = len(dataset)
    if total_samples == 0:
        return dataset

    sample_count = 0
    if sample_fraction and sample_fraction > 0.0:
        sample_count = max(1, round(total_samples * sample_fraction))
    elif sample_size and sample_size > 0:
        sample_count = sample_size

    sample_count = min(sample_count, total_samples)
    if sample_count <= 0 or sample_count >= total_samples:
        return dataset

    rng = random.Random(seed)
    indices = rng.sample(range(total_samples), sample_count)
    logger.info(
        f"{label} sampled: {sample_count}/{total_samples} samples "
        f"(seed={seed})"
    )
    return Subset(dataset, indices)


def maybe_run_initial_eval(
    *,
    config,
    model,
    dataloader,
    is_vlm,
    wandb_run,
    metrics_file,
    run_start_time,
    run_eval_fn=run_eval,
):
    if not getattr(config, "eval_initial", False) or dataloader is None:
        return None

    logger.info("=" * 70)
    logger.info("Running initial eval before training...")
    logger.info("=" * 70)
    return run_eval_fn(
        model=model,
        dataloader=dataloader,
        config=config,
        is_vlm=is_vlm,
        step=0,
        wandb_run=wandb_run,
        metrics_file=metrics_file,
        run_start_time=run_start_time,
    )


def main():
    args = parse_args()
    yaml_config = {}

    # Load configuration
    if args.config:
        logger.info(f"Loading configuration from {args.config}")
        yaml_config = load_yaml_config(args.config)
        config = load_training_config(args.config)
        optimizer_type = get_optimizer_type(yaml_config)
        num_workers = get_num_workers(yaml_config)
    else:
        logger.info("Using default configuration")
        config = CPUMasterConfig(
            model_name="Qwen/Qwen2.5-7B-Instruct",
            max_seq_len=1024,
            batch_size=148,
            gradient_accumulation_steps=1,
            num_steps=100,
            learning_rate=1e-5,
            weight_decay=0.01,
            checkpoint_interval=4,
            dataset_path="dataset/Math/train",
            num_grad_slabs=12,
            device=0,
            dtype=torch.bfloat16,
            seed=42,
            log_interval=1,
        )
        optimizer_type = "deepspeed_adam"
        num_workers = 2

    # Override with command line arguments
    if args.model_name:
        config.model_name = args.model_name
    if args.dataset_path:
        config.dataset_path = args.dataset_path
    if args.dataset_name:
        config.dataset_name = args.dataset_name
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.max_seq_len:
        config.max_seq_len = args.max_seq_len
    if args.num_steps:
        config.num_steps = args.num_steps
    if args.devices:
        config.devices = [int(d) for d in args.devices.split(',')]
        config.world_size = len(config.devices)
    apply_env_runtime_overrides(config)

    wandb_run = init_wandb(yaml_config, args.config, config)
    metrics_file, metrics_path = init_metrics_jsonl(yaml_config)
    final_model_dir = get_final_model_dir(yaml_config)
    save_final_model = should_save_final_model(yaml_config, final_model_dir)

    logger.info("=" * 70)
    if config.world_size > 1:
        logger.info("MEGATRAIN: RAM-CENTRIC MULTI-GPU DATA PARALLEL TRAINING")
    else:
        logger.info("MEGATRAIN: RAM-CENTRIC SINGLE-GPU TRAINING")
    logger.info("=" * 70)
    logger.info(f"Model: {config.model_name}")
    logger.info(f"Attention: {config.attn_implementation}")
    logger.info(f"Dataset: {config.dataset_path or config.dataset_name}")
    if config.eval_dataset_path:
        logger.info(f"Eval dataset: {config.eval_dataset_path}")
    if save_final_model:
        logger.info(f"Final checkpoint export: {final_model_dir}")
    logger.info(f"Batch size: {config.batch_size}" +
                (f" ({config.batch_size // config.world_size} per GPU x {config.world_size} GPUs)"
                 if config.world_size > 1 else ""))
    logger.info(f"Training steps: {config.num_steps}")
    logger.info(f"Learning rate: {config.learning_rate}")
    if config.lazy_zero_waste_recompute:
        logger.info("LAZY-Train mode: zero-waste recompute enabled")
    if config.lazy_schedule_path:
        logger.info(f"LAZY-Train schedule path: {config.lazy_schedule_path}")
    logger.info(
        f"Non-finite gradient handling: skip={config.skip_nonfinite_grad}, "
        f"abort_after={config.nonfinite_grad_abort_after} consecutive skipped optimizer steps"
    )
    if config.world_size > 1:
        logger.info(f"Devices: {config.devices}")

    torch.manual_seed(config.seed)

    # Load tokenizer and detect VLM
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name, trust_remote_code=config.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Auto-detect VLM: check if model config has vision_config
    model_config = AutoConfig.from_pretrained(
        config.model_name, trust_remote_code=config.trust_remote_code
    )
    is_vlm = hasattr(model_config, 'vision_config') or (
        HAS_VLM_CLASS and type(model_config) in AutoModelForImageTextToText._model_mapping.keys()
    )

    processor = None
    if is_vlm:
        logger.info("VLM detected — loading with AutoModelForImageTextToText + AutoProcessor")
        processor = AutoProcessor.from_pretrained(
            config.model_name, trust_remote_code=config.trust_remote_code
        )
        load_class = AutoModelForImageTextToText if HAS_VLM_CLASS else AutoModelForCausalLM
    else:
        load_class = AutoModelForCausalLM

    # Load model with specified attention implementation
    logger.info(f"Loading model with attn_implementation='{config.attn_implementation}'...")
    hf_model = load_class.from_pretrained(
        config.model_name,
        torch_dtype=config.dtype,
        device_map="cpu",
        trust_remote_code=config.trust_remote_code,
        attn_implementation=config.attn_implementation,
    )

    # Verify attention implementation was applied
    attn_impl = getattr(hf_model.config, '_attn_implementation', 'unknown')
    logger.info(f"Model loaded. Attention implementation: {attn_impl}")
    if is_vlm:
        logger.info(f"VLM mode: vision encoder will be CPU-offloaded")

    # Create CPU Master model
    model = CPUMasterModel(hf_model, config)
    del hf_model
    trainable_named_params = list(iter_optimizer_named_parameters(model))
    trainable_params = [param for _, param in trainable_named_params]

    # Setup optimizer
    if optimizer_type == "deepspeed_adam":
        if not CPU_ADAM_AVAILABLE:
            raise ImportError("optimizer.type=deepspeed_adam but DeepSpeedCPUAdam is not available")
        logger.info("Using DeepSpeed CPUAdam optimizer (SIMD-accelerated)")
        optimizer = DeepSpeedCPUAdam(
            trainable_params,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
            weight_decay=config.weight_decay,
            adamw_mode=True
        )
    elif optimizer_type == "cpu_adamw_8bit":
        optimizer_block_size = get_optimizer_block_size(yaml_config)
        logger.info(
            "Using LazyTrain CPU AdamW 8-bit optimizer "
            f"(block_size={optimizer_block_size})"
        )
        optimizer = CPUAdamW8bit(
            trainable_params,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
            weight_decay=config.weight_decay,
            block_size=optimizer_block_size,
        )
        logger.info(
            "LazyTrain CPU AdamW 8-bit fused backend: "
            f"{'available' if optimizer.fused_available else 'unavailable; using Python fallback'}"
        )
    elif optimizer_type == "hybrid_adamw_8bit":
        optimizer_block_size = get_optimizer_block_size(yaml_config)
        optimizer_8bit_fraction = get_optimizer_8bit_fraction(yaml_config)
        logger.info(
            "Using LazyTrain hybrid optimizer: DeepSpeed CPUAdam + CPU AdamW 8-bit "
            f"(8bit_fraction={optimizer_8bit_fraction:.4f}, block_size={optimizer_block_size})"
        )
        optimizer = HybridCPUAdamW8bit(
            trainable_named_params,
            eight_bit_fraction=optimizer_8bit_fraction,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
            weight_decay=config.weight_decay,
            block_size=optimizer_block_size,
        )
        logger.info(
            "LazyTrain hybrid optimizer partition: "
            f"8bit_params={len(optimizer.eight_bit_param_names)} "
            f"({optimizer.eight_bit_numel / 1e9:.2f}B params), "
            f"fast_params={len(optimizer.fast_param_names)} "
            f"({optimizer.fast_numel / 1e9:.2f}B params), "
            f"8bit_fused={'available' if optimizer.fused_available else 'unavailable'}"
        )
    else:
        logger.info("Using PyTorch AdamW optimizer")
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
            weight_decay=config.weight_decay
        )

    log_optimizer_phases = optimizer_type in ("cpu_adamw_8bit", "hybrid_adamw_8bit")
    fast_grad_clip_enabled = get_fast_grad_clip_enabled(yaml_config, optimizer_type)

    # Setup dataset (universal: uses tokenizer's native chat template)
    dataset_kwargs = dict(
        system_prompt=config.system_prompt if config.system_prompt else None,
        train_on_prompt=config.train_on_prompt,
        template=config.template,
        enable_thinking=config.enable_thinking,
        preserve_thinking=config.preserve_thinking,
        processor=processor,
    )
    if config.dataset_name:
        dataset = ChatDataset(
            tokenizer, config.max_seq_len,
            dataset_name=config.dataset_name,
            dataset_dir=config.dataset_dir,
            **dataset_kwargs,
        )
    else:
        dataset = ChatDataset(
            tokenizer, config.max_seq_len,
            dataset_path=config.dataset_path,
            query_field=config.query_field,
            response_field=config.response_field,
            **dataset_kwargs,
        )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, collate_fn=collate_fn, num_workers=num_workers)
    data_iter = iter(dataloader)

    initial_eval_dataloader = None
    eval_dataloader = None
    eval_interval_steps = config.eval_interval_steps
    if config.eval_dataset_path:
        eval_batch_size = config.eval_batch_size or config.batch_size
        full_eval_dataset = ChatDataset(
            tokenizer, config.max_seq_len,
            dataset_path=config.eval_dataset_path,
            query_field=config.query_field,
            response_field=config.response_field,
            **dataset_kwargs,
        )
        if config.eval_initial:
            initial_eval_dataset = sample_eval_dataset(
                full_eval_dataset,
                sample_fraction=config.eval_initial_sample_fraction,
                seed=config.eval_seed,
                label="Initial eval",
            )
            initial_eval_dataloader = DataLoader(
                initial_eval_dataset,
                batch_size=eval_batch_size,
                collate_fn=collate_fn,
                num_workers=config.eval_num_workers if hasattr(config, "eval_num_workers") else num_workers,
            )
        eval_dataset = sample_eval_dataset(
            full_eval_dataset,
            sample_size=config.eval_sample_size,
            seed=config.eval_seed,
            label="Eval",
        )
        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=eval_batch_size,
            collate_fn=collate_fn,
            num_workers=config.eval_num_workers if hasattr(config, "eval_num_workers") else num_workers,
        )
        if eval_interval_steps <= 0 and config.eval_interval_epoch_fraction > 0:
            steps_per_epoch = math.ceil(len(dataset) / config.batch_size)
            eval_interval_steps = max(1, round(steps_per_epoch * config.eval_interval_epoch_fraction))
        logger.info(
            f"Eval enabled: {len(eval_dataset)} samples, batch_size={eval_batch_size}, "
            f"interval_steps={eval_interval_steps}, max_batches={config.eval_max_batches or 'all'}"
        )
        if initial_eval_dataloader is not None:
            logger.info(
                f"Initial eval enabled: {len(initial_eval_dataloader.dataset)} samples, "
                f"batch_size={eval_batch_size}"
            )

    # Training metrics
    total_loss = 0.0
    losses = []
    for dev_id in config.devices:
        torch.cuda.reset_peak_memory_stats(dev_id)

    step_times = []
    throughputs = []
    gpu_mems = []
    cpu_mems = []
    process = psutil.Process()
    run_start_time = time.time()
    optimizer_steps = 0
    skipped_optimizer_steps = 0
    nonfinite_grad_steps = 0
    consecutive_nonfinite_grad_steps = 0

    maybe_run_initial_eval(
        config=config,
        model=model,
        dataloader=initial_eval_dataloader,
        is_vlm=is_vlm,
        wandb_run=wandb_run,
        metrics_file=metrics_file,
        run_start_time=run_start_time,
    )
    for dev_id in config.devices:
        torch.cuda.reset_peak_memory_stats(dev_id)

    logger.info("=" * 70)
    logger.info("Starting training...")
    logger.info("=" * 70)
    num_params = sum(p.numel() for p in trainable_params)

    # Training loop
    for step in range(config.num_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        start_time = time.perf_counter()

        # Forward and backward
        fwd_kwargs = {}
        if is_vlm and "pixel_values" in batch:
            fwd_kwargs["pixel_values"] = batch["pixel_values"]
            # Pass any additional vision kwargs (e.g., image_grid_thw for Qwen-VL)
            for k in batch:
                if k not in ("input_ids", "attention_mask", "labels", "pixel_values", "prompt_length"):
                    fwd_kwargs[k] = batch[k]

        loss_val, n_tokens, timing = model.forward_and_backward(
            batch["input_ids"], batch["attention_mask"], batch["labels"], **fwd_kwargs
        )

        loss_is_finite = math.isfinite(float(loss_val))

        # Optimizer step
        grad_norm_value = None
        grad_norm_is_finite = None
        optimizer_step_taken = False
        skipped_optimizer_step = False
        grad_clip_time = 0.0
        optimizer_step_time = 0.0
        param_sync_time = 0.0
        zero_grad_time = 0.0
        nonfinite_reason = ""
        nonfinite_grad_summaries = []
        fatal_nonfinite_error = None
        if (step + 1) % config.gradient_accumulation_steps == 0:
            if log_optimizer_phases:
                logger.info(f"optimizer phase start: grad_clip at train step {step + 1}")
            grad_clip_start = time.perf_counter()
            if fast_grad_clip_enabled:
                grad_norm_value, nonfinite_grad_summaries = fast_clip_grad_norm_(
                    trainable_named_params, config.max_grad_norm
                )
            else:
                grad_norm_value, nonfinite_grad_summaries = stable_clip_grad_norm_(
                    trainable_named_params, config.max_grad_norm
                )
            grad_clip_time = time.perf_counter() - grad_clip_start
            if log_optimizer_phases:
                logger.info(
                    "optimizer phase done: "
                    f"grad_clip {grad_clip_time:.2f}s at train step {step + 1}"
                )
            grad_norm_is_finite = math.isfinite(grad_norm_value)

            if not loss_is_finite or not grad_norm_is_finite:
                skipped_optimizer_step = True
                skipped_optimizer_steps += 1
                nonfinite_grad_steps += 1
                consecutive_nonfinite_grad_steps += 1

                reasons = []
                if not loss_is_finite:
                    reasons.append(f"loss={loss_val}")
                if not grad_norm_is_finite:
                    reasons.append(f"grad_norm={grad_norm_value}")
                nonfinite_reason = ", ".join(reasons)

                logger.error(
                    f"Skipping optimizer step at train step {step + 1}: {nonfinite_reason}. "
                    f"consecutive_skips={consecutive_nonfinite_grad_steps}"
                )
                for summary in nonfinite_grad_summaries:
                    logger.error(f"  Non-finite gradient source: {summary}")
                zero_grad_start = time.perf_counter()
                model.zero_grad()
                optimizer.zero_grad()
                zero_grad_time = time.perf_counter() - zero_grad_start

                if not config.skip_nonfinite_grad:
                    fatal_nonfinite_error = (
                        f"Non-finite training values at step {step + 1}: {nonfinite_reason}"
                    )
                if (
                    config.nonfinite_grad_abort_after > 0
                    and consecutive_nonfinite_grad_steps >= config.nonfinite_grad_abort_after
                ):
                    fatal_nonfinite_error = (
                        "Aborting after "
                        f"{consecutive_nonfinite_grad_steps} consecutive non-finite optimizer skips"
                    )
            else:
                if log_optimizer_phases:
                    logger.info(f"optimizer phase start: optimizer.step at train step {step + 1}")
                optimizer_start = time.perf_counter()
                optimizer.step()
                optimizer_step_time = time.perf_counter() - optimizer_start
                if log_optimizer_phases:
                    logger.info(
                        "optimizer phase done: "
                        f"optimizer.step {optimizer_step_time:.2f}s at train step {step + 1}"
                    )
                    logger.info(f"optimizer phase start: param sync at train step {step + 1}")
                sync_start = time.perf_counter()
                model._sync_params_to_gpu()
                param_sync_time = time.perf_counter() - sync_start
                if log_optimizer_phases:
                    logger.info(
                        "optimizer phase done: "
                        f"param sync {param_sync_time:.2f}s at train step {step + 1}"
                    )
                optimizer_steps += 1
                consecutive_nonfinite_grad_steps = 0
                optimizer_step_taken = True
                if log_optimizer_phases:
                    logger.info(f"optimizer phase start: zero_grad at train step {step + 1}")
                zero_grad_start = time.perf_counter()
                model.zero_grad()
                optimizer.zero_grad()
                zero_grad_time = time.perf_counter() - zero_grad_start
                if log_optimizer_phases:
                    logger.info(
                        "optimizer phase done: "
                        f"zero_grad {zero_grad_time:.2f}s at train step {step + 1}"
                    )

        step_time = time.perf_counter() - start_time

        # Calculate metrics
        gpu_mem = max(torch.cuda.max_memory_allocated(d) for d in config.devices) / 1024**3
        cpu_mem = process.memory_info().rss / 1024**3

        total_seq_tokens = config.batch_size * config.max_seq_len
        flops = 6 * num_params * total_seq_tokens
        tflops = (flops / 1e12) / step_time

        fwd_time = timing['forward']
        bwd_time = timing['backward']

        step_times.append(step_time)
        throughputs.append(tflops)
        gpu_mems.append(gpu_mem)
        cpu_mems.append(cpu_mem)

        if loss_is_finite:
            total_loss += loss_val
            losses.append(loss_val)

        # Logging
        if (step + 1) % config.log_interval == 0:
            avg_loss = total_loss / len(losses) if losses else float("nan")
            tps = total_seq_tokens / step_time
            mem_alloc = max(torch.cuda.memory_allocated(d) for d in config.devices) / 1024**3
            mem_reserved = max(torch.cuda.memory_reserved(d) for d in config.devices) / 1024**3

            logger.info(f"Step {step+1}/{config.num_steps} | Loss {loss_val:.4f} | Avg {avg_loss:.4f}")
            logger.info(f"  Time: {step_time:.2f}s | Tokens/s {tps:.1f} | TFLOPS {tflops:.1f}")
            logger.info(f"  FWD: {fwd_time:.2f}s | BWD: {bwd_time:.2f}s")
            logger.info(
                "  OPT: "
                f"grad_clip {grad_clip_time:.2f}s | "
                f"step {optimizer_step_time:.2f}s | "
                f"sync {param_sync_time:.2f}s | "
                f"zero_grad {zero_grad_time:.2f}s"
            )
            logger.info(f"  GPU: {gpu_mem:.2f}GB peak (alloc {mem_alloc:.2f}GB / reserved {mem_reserved:.2f}GB)")
            logger.info(f"  CPU: {cpu_mem:.2f}GB")

            lazy_schedule = getattr(model, "lazy_schedule", None)
            lazy_num_checkpoints = len(lazy_schedule.checkpoints) if lazy_schedule is not None else 0
            lazy_num_gpu_checkpoints = (
                len(lazy_schedule.gpu_checkpoint_set) if lazy_schedule is not None else 0
            )
            lazy_num_cpu_offload_checkpoints = (
                len(lazy_schedule.cpu_offload_set) if lazy_schedule is not None else 0
            )
            lazy_num_nvme_offload_checkpoints = (
                len(lazy_schedule.nvme_offload_set) if lazy_schedule is not None else 0
            )

            metrics = {
                "timestamp": time.time(),
                "elapsed_sec": time.time() - run_start_time,
                "step": step + 1,
                "num_steps": config.num_steps,
                "model": config.model_name,
                "dataset": config.dataset_path or config.dataset_name,
                "optimizer": optimizer_type,
                "attn_implementation": config.attn_implementation,
                "template": config.template,
                "enable_thinking": config.enable_thinking,
                "batch_size": config.batch_size,
                "max_seq_len": config.max_seq_len,
                "tokens_per_step_configured": total_seq_tokens,
                "tokens_reported": n_tokens,
                "num_params": num_params,
                "checkpoint_interval": config.checkpoint_interval,
                "num_grad_slabs": config.num_grad_slabs,
                "lazy_schedule_path": config.lazy_schedule_path,
                "lazy_zero_waste_recompute": config.lazy_zero_waste_recompute,
                "lazy_nvme_offload_dir": config.lazy_nvme_offload_dir,
                "lazy_nvme_mode": config.lazy_nvme_mode,
                "lazy_nvme_prefetch_distance": config.lazy_nvme_prefetch_distance,
                "lazy_num_checkpoints": lazy_num_checkpoints,
                "lazy_num_gpu_checkpoints": lazy_num_gpu_checkpoints,
                "lazy_num_cpu_offload_checkpoints": lazy_num_cpu_offload_checkpoints,
                "lazy_num_nvme_offload_checkpoints": lazy_num_nvme_offload_checkpoints,
                "loss": loss_val,
                "loss_is_finite": loss_is_finite,
                "avg_loss": avg_loss,
                "step_time_sec": step_time,
                "tokens_per_sec": tps,
                "samples_per_sec": config.batch_size / step_time,
                "tflops": tflops,
                "forward_sec": fwd_time,
                "backward_sec": bwd_time,
                "grad_clip_sec": grad_clip_time,
                "optimizer_step_sec": optimizer_step_time,
                "param_sync_sec": param_sync_time,
                "zero_grad_sec": zero_grad_time,
                "gpu_peak_gb": gpu_mem,
                "gpu_allocated_gb": mem_alloc,
                "gpu_reserved_gb": mem_reserved,
                "cpu_rss_gb": cpu_mem,
                "grad_norm": grad_norm_value,
                "grad_norm_is_finite": grad_norm_is_finite,
                "optimizer_step": optimizer_step_taken,
                "optimizer_steps": optimizer_steps,
                "skipped_optimizer_step": skipped_optimizer_step,
                "skipped_optimizer_steps": skipped_optimizer_steps,
                "nonfinite_grad_steps": nonfinite_grad_steps,
                "consecutive_nonfinite_grad_steps": consecutive_nonfinite_grad_steps,
                "nonfinite_reason": nonfinite_reason,
                "nonfinite_grad_summaries": nonfinite_grad_summaries,
            }
            if metrics_file is not None:
                metrics_file.write(json.dumps(sanitize_for_json(metrics), sort_keys=True, allow_nan=False) + "\n")

            if wandb_run is not None:
                wandb_metrics = {
                    "train/loss": loss_val,
                    "train_loss": loss_val,
                    "train/avg_loss": avg_loss,
                    "train_avg_loss": avg_loss,
                    "train/loss_is_finite": int(loss_is_finite),
                    "train/step_time_sec": step_time,
                    "train/tokens_per_sec": tps,
                    "train/samples_per_sec": config.batch_size / step_time,
                    "train/tflops": tflops,
                    "train/grad_clip_sec": grad_clip_time,
                    "train/optimizer_step_sec": optimizer_step_time,
                    "train/param_sync_sec": param_sync_time,
                    "train/zero_grad_sec": zero_grad_time,
                    "train/optimizer_step": int(optimizer_step_taken),
                    "train/optimizer_steps": optimizer_steps,
                    "train/skipped_optimizer_step": int(skipped_optimizer_step),
                    "train/skipped_optimizer_steps": skipped_optimizer_steps,
                    "train/nonfinite_grad_steps": nonfinite_grad_steps,
                    "train/consecutive_nonfinite_grad_steps": consecutive_nonfinite_grad_steps,
                    "train/grad_norm_is_finite": int(grad_norm_is_finite)
                    if grad_norm_is_finite is not None else None,
                    "time/forward_sec": fwd_time,
                    "time/backward_sec": bwd_time,
                    "memory/gpu_peak_gb": gpu_mem,
                    "memory/gpu_allocated_gb": mem_alloc,
                    "memory/gpu_reserved_gb": mem_reserved,
                    "memory/cpu_rss_gb": cpu_mem,
                    "train/tokens": n_tokens,
                    "paper/batch_size": config.batch_size,
                    "paper/max_seq_len": config.max_seq_len,
                    "paper/tokens_per_step": total_seq_tokens,
                    "lazy/schedule_enabled": int(bool(config.lazy_schedule_path)),
                    "lazy/schedule_path": config.lazy_schedule_path,
                    "lazy/zero_waste_recompute": int(config.lazy_zero_waste_recompute),
                    "lazy/nvme_offload_dir": config.lazy_nvme_offload_dir,
                    "lazy/nvme_mode": config.lazy_nvme_mode,
                    "lazy/nvme_prefetch_distance": config.lazy_nvme_prefetch_distance,
                    "lazy/num_checkpoints": lazy_num_checkpoints,
                    "lazy/num_gpu_checkpoints": lazy_num_gpu_checkpoints,
                    "lazy/num_cpu_offload_checkpoints": lazy_num_cpu_offload_checkpoints,
                    "lazy/num_nvme_offload_checkpoints": lazy_num_nvme_offload_checkpoints,
                }
                if grad_norm_value is not None and math.isfinite(grad_norm_value):
                    wandb_metrics["train/grad_norm"] = grad_norm_value
                wandb_metrics = {
                    k: v for k, v in wandb_metrics.items()
                    if not (isinstance(v, float) and not math.isfinite(v)) and v is not None
                }
                wandb_run.log(wandb_metrics, step=step + 1)

        if fatal_nonfinite_error is not None:
            raise RuntimeError(fatal_nonfinite_error)

        if eval_dataloader is not None and eval_interval_steps > 0 and (step + 1) % eval_interval_steps == 0:
            run_eval(
                model=model,
                dataloader=eval_dataloader,
                config=config,
                is_vlm=is_vlm,
                step=step + 1,
                wandb_run=wandb_run,
                metrics_file=metrics_file,
                run_start_time=run_start_time,
            )

    if (
        eval_dataloader is not None
        and eval_interval_steps > 0
        and config.num_steps % eval_interval_steps != 0
    ):
        run_eval(
            model=model,
            dataloader=eval_dataloader,
            config=config,
            is_vlm=is_vlm,
            step=config.num_steps,
            wandb_run=wandb_run,
            metrics_file=metrics_file,
            run_start_time=run_start_time,
        )

    # Training summary
    initial_loss = losses[0] if losses else 0.0
    final_loss = losses[-1] if losses else 0.0
    loss_reduction = ((initial_loss - final_loss) / initial_loss * 100) if initial_loss > 0 else 0.0

    logger.info("=" * 70)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Loss: {initial_loss:.4f} -> {final_loss:.4f} ({loss_reduction:.1f}% reduction)")
    peak_gpu = max(torch.cuda.max_memory_allocated(d) for d in config.devices) / 1024**3
    logger.info(f"Peak GPU: {peak_gpu:.2f} GB" +
                (f" (per device, {config.world_size} GPUs)" if config.world_size > 1 else ""))
    logger.info(f"Peak CPU: {max(cpu_mems):.2f} GB")
    logger.info("")
    logger.info("Performance Metrics:")
    logger.info(f"  Avg Latency: {sum(step_times)/len(step_times):.3f}s per step")
    logger.info(f"  Avg Throughput: {sum(throughputs)/len(throughputs):.1f} TFLOPS")

    if wandb_run is not None:
        wandb_run.summary["initial_loss"] = initial_loss
        wandb_run.summary["final_loss"] = final_loss
        wandb_run.summary["loss_reduction_pct"] = loss_reduction
        wandb_run.summary["peak_gpu_gb"] = peak_gpu
        wandb_run.summary["peak_cpu_gb"] = max(cpu_mems)
        wandb_run.summary["avg_latency_sec"] = sum(step_times) / len(step_times)
        wandb_run.summary["avg_tflops"] = sum(throughputs) / len(throughputs)

    if save_final_model:
        if not final_model_dir:
            raise ValueError("output.save_final_model is true but no final_model_dir was provided")
        export_start = time.perf_counter()
        save_cpu_master_pretrained(
            model=model,
            tokenizer=tokenizer,
            source_model_dir=config.model_name,
            output_dir=final_model_dir,
            metadata={
                "num_steps": config.num_steps,
                "batch_size": config.batch_size,
                "max_seq_len": config.max_seq_len,
                "dataset_path": config.dataset_path,
                "eval_dataset_path": config.eval_dataset_path,
                "optimizer": optimizer_type,
            },
        )
        export_time = time.perf_counter() - export_start
        if wandb_run is not None:
            wandb_run.summary["final_model_dir"] = final_model_dir
            wandb_run.summary["final_model_export_sec"] = export_time
        if metrics_file is not None:
            metrics_file.write(json.dumps(sanitize_for_json({
                "timestamp": time.time(),
                "elapsed_sec": time.time() - run_start_time,
                "phase": "export",
                "step": config.num_steps,
                "final_model_dir": final_model_dir,
                "export_time_sec": export_time,
            }), sort_keys=True, allow_nan=False) + "\n")

    if wandb_run is not None:
        wandb_run.finish()

    if metrics_file is not None:
        metrics_file.close()

    # Cleanup
    model.cleanup()


if __name__ == "__main__":
    main()
