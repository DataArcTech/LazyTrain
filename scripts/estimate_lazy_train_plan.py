#!/usr/bin/env python
"""Estimate a LAZY-Train schedule from a HuggingFace model config."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from transformers import AutoConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from infinity.optimizer_8bit import DEFAULT_8BIT_BLOCK_SIZE, estimate_adamw_state_bytes
from infinity.scheduler.lazy_train import LazyTrainSchedule, solve_lazy_activation_schedule
from scripts.solve_lazy_train_schedule import compute_comm_window_capacity_bytes


GIB = 1024**3
DEFAULT_CPU_MEMORY_BUDGET_GB = 360.0
DEFAULT_GPU_MEMORY_GB = 80.0
DEFAULT_PEAK_CAP_GB = 70.0
DEFAULT_BANDWIDTH_GBPS = 12.0
DEFAULT_GPU_RUNTIME_OVERHEAD_GB = 40.0


@dataclass(frozen=True)
class EstimateOptions:
    batch_size: int = 32
    min_batch_size: int = 1
    max_seq_len: int = 1024
    dtype_bytes: int = 2
    gpu_memory_gb: float = DEFAULT_GPU_MEMORY_GB
    peak_cap_gb: float = DEFAULT_PEAK_CAP_GB
    cpu_memory_budget_gb: float = DEFAULT_CPU_MEMORY_BUDGET_GB
    cpu_extra_overhead_gb: float = 32.0
    gpu_runtime_overhead_gb: float = DEFAULT_GPU_RUNTIME_OVERHEAD_GB
    h2d_bandwidth_gbps: float = DEFAULT_BANDWIDTH_GBPS
    d2h_bandwidth_gbps: float = DEFAULT_BANDWIDTH_GBPS
    activation_comm_capacity_fraction: float = 1.0
    activation_comm_window_ms_scale: float = 5.0
    include_param_grad_pcie: bool = True
    param_h2d_multiplier: float = 1.0
    grad_d2h_multiplier: float = 1.0
    optimizer_state_mode: str = "hybrid_8bit_adam"
    optimizer_8bit_fraction: float = 0.02
    optimizer_block_size: int = DEFAULT_8BIT_BLOCK_SIZE
    layer_recompute_ms: float = 20.0
    max_segment_layers: int = 4
    checkpoint_penalty: float = 1e-5
    time_limit_sec: float = 30.0
    mip_gap: float = 0.0
    allow_cpu_offload: bool = True
    zero_waste_recompute: bool = True


@dataclass(frozen=True)
class EstimateResult:
    feasible: bool
    batch_size: Optional[int]
    reason: str
    summary: dict[str, Any]
    schedule: Optional[LazyTrainSchedule] = None


def get_text_config(config):
    return getattr(config, "text_config", config)


def namespace_from_dict(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: namespace_from_dict(v) for k, v in value.items()})
    if isinstance(value, list):
        return [namespace_from_dict(v) for v in value]
    return value


def load_config_for_estimator(model: str, *, trust_remote_code: bool = False):
    """Load config through Transformers, with a local JSON fallback.

    The fallback lets the estimator inspect new architectures whose
    `model_type` is not supported by the installed Transformers version yet.
    """
    try:
        return AutoConfig.from_pretrained(model, trust_remote_code=trust_remote_code)
    except Exception:
        path = Path(model)
        config_path = path if path.is_file() else path / "config.json"
        if not config_path.exists():
            raise
        with config_path.open("r", encoding="utf-8") as handle:
            return namespace_from_dict(json.load(handle))


def get_int_attr(config, names: list[str], default: Optional[int] = None) -> Optional[int]:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    return default


def estimate_layer_param_numels(text_config) -> list[int]:
    """Estimate trainable parameter counts per transformer layer.

    Dense decoder layers use q/k/v/o attention projections, three MLP matrices,
    and two layer norms. MoE-style configs are handled conservatively by counting
    all local experts because optimizer state must exist for every trainable
    expert parameter, even if only a subset is active per token.
    """
    hidden_size = int(getattr(text_config, "hidden_size"))
    intermediate_size = int(getattr(text_config, "intermediate_size"))
    num_layers = int(getattr(text_config, "num_hidden_layers"))
    num_attention_heads = int(getattr(text_config, "num_attention_heads"))
    num_key_value_heads = get_int_attr(
        text_config,
        ["num_key_value_heads", "num_kv_heads"],
        num_attention_heads,
    )
    head_dim = get_int_attr(
        text_config,
        ["head_dim"],
        hidden_size // num_attention_heads,
    )
    kv_size = int(num_key_value_heads) * int(head_dim)

    attention_params = (
        hidden_size * hidden_size
        + hidden_size * kv_size
        + hidden_size * kv_size
        + hidden_size * hidden_size
    )

    num_experts = get_int_attr(
        text_config,
        ["num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"],
        0,
    )
    if num_experts and num_experts > 0:
        mlp_params = int(num_experts) * 3 * hidden_size * intermediate_size
        mlp_params += hidden_size * int(num_experts)
        shared_experts = get_int_attr(
            text_config,
            ["num_shared_experts", "n_shared_experts"],
            0,
        )
        if shared_experts and shared_experts > 0:
            mlp_params += int(shared_experts) * 3 * hidden_size * intermediate_size
    else:
        mlp_params = 3 * hidden_size * intermediate_size

    norm_params = 2 * hidden_size
    per_layer = int(attention_params + mlp_params + norm_params)
    return [per_layer for _ in range(num_layers)]


def estimate_model_param_count(text_config) -> int:
    hidden_size = int(getattr(text_config, "hidden_size"))
    vocab_size = int(getattr(text_config, "vocab_size"))
    layer_params = sum(estimate_layer_param_numels(text_config))
    embedding_params = vocab_size * hidden_size
    final_norm_params = hidden_size
    tied = bool(getattr(text_config, "tie_word_embeddings", False))
    lm_head_params = 0 if tied else vocab_size * hidden_size
    return int(embedding_params + layer_params + final_norm_params + lm_head_params)


def estimate_embedding_head_numel(text_config) -> int:
    hidden_size = int(getattr(text_config, "hidden_size"))
    vocab_size = int(getattr(text_config, "vocab_size"))
    total = vocab_size * hidden_size
    total += hidden_size
    if not bool(getattr(text_config, "tie_word_embeddings", False)):
        total += vocab_size * hidden_size
    return int(total)


def estimate_layer_group_count(text_config, layer_param_numels: list[int]) -> int:
    layer_types = list(getattr(text_config, "layer_types", []) or [])
    if layer_types:
        return max(1, len(set(layer_types)))
    return max(1, len(set(layer_param_numels)))


def estimate_static_gpu_bytes(
    text_config,
    *,
    dtype_bytes: int,
    layer_group_count: Optional[int] = None,
    runtime_overhead_gb: float = DEFAULT_GPU_RUNTIME_OVERHEAD_GB,
) -> int:
    """Estimate GPU memory that is not controlled by activation checkpoint count."""
    layer_param_numels = estimate_layer_param_numels(text_config)
    max_layer_numel = max(layer_param_numels)
    if layer_group_count is None:
        layer_group_count = estimate_layer_group_count(text_config, layer_param_numels)

    double_buffer_bytes = 2 * max_layer_numel * dtype_bytes
    template_bytes = 2 * layer_group_count * max_layer_numel * dtype_bytes
    embedding_head_bytes = estimate_embedding_head_numel(text_config) * dtype_bytes
    overhead_bytes = int(max(0.0, runtime_overhead_gb) * GIB)
    return int(double_buffer_bytes + template_bytes + embedding_head_bytes + overhead_bytes)


def estimate_layer_costs(text_config, base_recompute_ms: float) -> list[float]:
    num_layers = int(getattr(text_config, "num_hidden_layers"))
    layer_types = list(getattr(text_config, "layer_types", []) or [])
    costs = []
    for i in range(num_layers):
        layer_type = layer_types[i] if i < len(layer_types) else "full_attention"
        costs.append(base_recompute_ms * (0.7 if layer_type == "linear_attention" else 1.0))
    return costs


def compute_cpu_base_bytes(text_config, options: EstimateOptions) -> dict[str, int]:
    num_params = estimate_model_param_count(text_config)
    param_bytes = num_params * options.dtype_bytes
    grad_bytes = param_bytes
    optimizer_fraction = options.optimizer_8bit_fraction
    if options.optimizer_state_mode == "fp32_adam":
        optimizer_fraction = 0.0
    elif options.optimizer_state_mode == "8bit_adam":
        optimizer_fraction = 1.0
    optimizer_bytes = estimate_adamw_state_bytes(
        num_params,
        mode=options.optimizer_state_mode,
        block_size=options.optimizer_block_size,
        eight_bit_fraction=optimizer_fraction,
    )
    overhead_bytes = int(max(0.0, options.cpu_extra_overhead_gb) * GIB)
    return {
        "num_params": num_params,
        "param_bytes": param_bytes,
        "grad_bytes": grad_bytes,
        "optimizer_bytes": optimizer_bytes,
        "overhead_bytes": overhead_bytes,
        "total_bytes": param_bytes + grad_bytes + optimizer_bytes + overhead_bytes,
    }


def summarize_bytes(num_bytes: int) -> float:
    return num_bytes / GIB


def estimate_once(text_config, options: EstimateOptions, batch_size: int) -> EstimateResult:
    hidden_size = int(getattr(text_config, "hidden_size"))
    num_layers = int(getattr(text_config, "num_hidden_layers"))
    activation_bytes = batch_size * options.max_seq_len * hidden_size * options.dtype_bytes
    cpu_base = compute_cpu_base_bytes(text_config, options)
    cpu_budget_bytes = int(options.cpu_memory_budget_gb * GIB) if options.cpu_memory_budget_gb > 0 else 0
    if cpu_budget_bytes and cpu_base["total_bytes"] > cpu_budget_bytes:
        return EstimateResult(
            feasible=False,
            batch_size=None,
            reason="cpu_base_exceeds_budget",
            summary={
                **base_summary(text_config, options, batch_size),
                "cpu_base_gb": summarize_bytes(cpu_base["total_bytes"]),
                "cpu_memory_budget_gb": options.cpu_memory_budget_gb,
                "cpu_shortfall_gb": summarize_bytes(cpu_base["total_bytes"] - cpu_budget_bytes),
                "suggestion": "increase_cpu_memory_or_reduce_optimizer_state",
            },
        )

    cpu_activation_budget_bytes = (
        max(0, cpu_budget_bytes - cpu_base["total_bytes"])
        if cpu_budget_bytes
        else None
    )

    static_gpu_bytes = estimate_static_gpu_bytes(
        text_config,
        dtype_bytes=options.dtype_bytes,
        runtime_overhead_gb=options.gpu_runtime_overhead_gb,
    )
    effective_peak_cap_gb = min(options.peak_cap_gb, options.gpu_memory_gb)
    peak_cap_bytes = int(effective_peak_cap_gb * GIB)
    activation_budget_bytes = peak_cap_bytes - static_gpu_bytes
    if activation_budget_bytes < 2 * activation_bytes:
        return EstimateResult(
            feasible=False,
            batch_size=batch_size,
            reason="gpu_activation_budget_too_small",
            summary={
                **base_summary(text_config, options, batch_size),
                "static_gpu_gb": summarize_bytes(static_gpu_bytes),
                "activation_bytes_per_checkpoint_gb": summarize_bytes(activation_bytes),
                "activation_budget_gb": summarize_bytes(max(0, activation_budget_bytes)),
                "required_min_activation_budget_gb": summarize_bytes(2 * activation_bytes),
                "suggestion": "reduce_batch_size_or_increase_gpu_peak_cap",
            },
        )

    layer_costs = estimate_layer_costs(text_config, options.layer_recompute_ms)
    d2h_capacity = compute_comm_window_capacity_bytes(
        layer_costs_ms=layer_costs,
        bandwidth_gbps=options.d2h_bandwidth_gbps,
        capacity_fraction=options.activation_comm_capacity_fraction,
        window_ms_scale=options.activation_comm_window_ms_scale,
    )
    h2d_capacity = compute_comm_window_capacity_bytes(
        layer_costs_ms=layer_costs,
        bandwidth_gbps=options.h2d_bandwidth_gbps,
        capacity_fraction=options.activation_comm_capacity_fraction,
        window_ms_scale=options.activation_comm_window_ms_scale,
    )
    layer_param_bytes = [n * options.dtype_bytes for n in estimate_layer_param_numels(text_config)]
    mandatory_h2d = None
    mandatory_d2h = None
    if options.include_param_grad_pcie:
        mandatory_h2d = [int(v * max(0.0, options.param_h2d_multiplier)) for v in layer_param_bytes]
        mandatory_d2h = [int(v * max(0.0, options.grad_d2h_multiplier)) for v in layer_param_bytes]

    h2d_ms = activation_bytes / max(options.h2d_bandwidth_gbps, 1e-9) / 1e9 * 1000.0
    d2h_ms = activation_bytes / max(options.d2h_bandwidth_gbps, 1e-9) / 1e9 * 1000.0
    try:
        schedule = solve_lazy_activation_schedule(
            num_layers=num_layers,
            activation_bytes=activation_bytes,
            activation_budget_bytes=activation_budget_bytes,
            layer_recompute_costs=layer_costs,
            max_segment_layers=options.max_segment_layers,
            cpu_activation_budget_bytes=cpu_activation_budget_bytes,
            cpu_offload_cost=h2d_ms + d2h_ms,
            d2h_window_capacity_bytes=d2h_capacity,
            h2d_window_capacity_bytes=h2d_capacity,
            mandatory_d2h_window_bytes=mandatory_d2h,
            mandatory_h2d_window_bytes=mandatory_h2d,
            d2h_bandwidth_gbps=options.d2h_bandwidth_gbps,
            h2d_bandwidth_gbps=options.h2d_bandwidth_gbps,
            allow_cpu_offload=options.allow_cpu_offload,
            skip_block_tail_recompute=options.zero_waste_recompute,
            checkpoint_penalty=options.checkpoint_penalty,
            time_limit_sec=options.time_limit_sec,
            mip_gap=options.mip_gap,
        )
    except Exception as exc:
        return EstimateResult(
            feasible=False,
            batch_size=batch_size,
            reason="solver_failed",
            summary={
                **base_summary(text_config, options, batch_size),
                "error": str(exc),
                "suggestion": "relax_constraints_or_increase_time_limit",
            },
        )

    summary = {
        **base_summary(text_config, options, batch_size),
        "feasible": True,
        "reason": "ok",
        "static_gpu_gb": summarize_bytes(static_gpu_bytes),
        "activation_bytes_per_checkpoint_gb": summarize_bytes(activation_bytes),
        "activation_budget_gb": summarize_bytes(activation_budget_bytes),
        "estimated_peak_cap_gb": effective_peak_cap_gb,
        "cpu_base_gb": summarize_bytes(cpu_base["total_bytes"]),
        "cpu_activation_budget_gb": (
            summarize_bytes(cpu_activation_budget_bytes)
            if cpu_activation_budget_bytes is not None
            else None
        ),
        "param_gb": summarize_bytes(cpu_base["param_bytes"]),
        "grad_gb": summarize_bytes(cpu_base["grad_bytes"]),
        "optimizer_state_gb": summarize_bytes(cpu_base["optimizer_bytes"]),
        "num_checkpoints": schedule.metadata.get("num_checkpoints"),
        "num_gpu_checkpoints": schedule.metadata.get("num_gpu_checkpoints"),
        "num_cpu_offload_checkpoints": schedule.metadata.get("num_cpu_offload_checkpoints"),
        "objective_value": schedule.objective_value,
        "exposed_activation_comm_ms": schedule.metadata.get("exposed_activation_comm_ms"),
        "mandatory_exposed_comm_ms": schedule.metadata.get("mandatory_exposed_comm_ms"),
        "d2h_window_capacity_gb": summarize_bytes(sum(d2h_capacity)),
        "h2d_window_capacity_gb": summarize_bytes(sum(h2d_capacity)),
        "mandatory_d2h_gb": summarize_bytes(sum(mandatory_d2h or [])),
        "mandatory_h2d_gb": summarize_bytes(sum(mandatory_h2d or [])),
        "checkpoints": schedule.checkpoints,
        "scip_status": schedule.metadata.get("scip_status"),
    }
    return EstimateResult(
        feasible=True,
        batch_size=batch_size,
        reason="ok",
        summary=summary,
        schedule=schedule,
    )


def base_summary(text_config, options: EstimateOptions, batch_size: int) -> dict[str, Any]:
    return {
        "batch_size": batch_size,
        "max_seq_len": options.max_seq_len,
        "dtype_bytes": options.dtype_bytes,
        "hidden_size": int(getattr(text_config, "hidden_size")),
        "num_layers": int(getattr(text_config, "num_hidden_layers")),
        "estimated_model_params_b": estimate_model_param_count(text_config) / 1e9,
        "gpu_memory_gb": options.gpu_memory_gb,
        "peak_cap_gb": options.peak_cap_gb,
        "cpu_memory_budget_gb": options.cpu_memory_budget_gb,
        "h2d_bandwidth_gbps": options.h2d_bandwidth_gbps,
        "d2h_bandwidth_gbps": options.d2h_bandwidth_gbps,
        "optimizer_state_mode": options.optimizer_state_mode,
        "optimizer_8bit_fraction": options.optimizer_8bit_fraction,
    }


def estimate_with_auto_batch(text_config, options: EstimateOptions) -> EstimateResult:
    if options.batch_size < options.min_batch_size:
        raise ValueError("batch_size must be >= min_batch_size")

    cpu_probe = estimate_once(text_config, options, options.batch_size)
    if cpu_probe.reason == "cpu_base_exceeds_budget":
        return cpu_probe
    if cpu_probe.feasible:
        return cpu_probe

    last_result = cpu_probe
    for batch_size in range(options.batch_size - 1, options.min_batch_size - 1, -1):
        candidate = estimate_once(text_config, options, batch_size)
        if candidate.reason == "cpu_base_exceeds_budget":
            return candidate
        if candidate.feasible:
            summary = dict(candidate.summary)
            summary["auto_batch_shrunk_from"] = options.batch_size
            return replace(candidate, summary=summary)
        last_result = candidate
    return last_result


def format_markdown(result: EstimateResult) -> str:
    s = result.summary
    lines = [
        "# LAZY-Train Resource Estimate",
        "",
        f"- Feasible: `{result.feasible}`",
        f"- Reason: `{result.reason}`",
        f"- Selected batch size: `{result.batch_size}`",
        f"- Model params estimate: `{s.get('estimated_model_params_b', 0):.2f}B`",
        f"- Layers / hidden: `{s.get('num_layers')}` / `{s.get('hidden_size')}`",
        f"- GPU cap: `{s.get('peak_cap_gb')}GB` of `{s.get('gpu_memory_gb')}GB`",
        f"- CPU memory budget: `{s.get('cpu_memory_budget_gb')}GB`",
        f"- PCIe H2D/D2H: `{s.get('h2d_bandwidth_gbps')}` / `{s.get('d2h_bandwidth_gbps')}` GB/s",
        "",
        "## Memory",
        "",
        f"- Static GPU estimate: `{s.get('static_gpu_gb', 0):.2f} GiB`",
        f"- Activation per checkpoint: `{s.get('activation_bytes_per_checkpoint_gb', 0):.4f} GiB`",
        f"- Activation budget: `{s.get('activation_budget_gb', 0):.2f} GiB`",
        f"- CPU base estimate: `{s.get('cpu_base_gb', 0):.2f} GiB`",
        f"- CPU activation budget: `{s.get('cpu_activation_budget_gb')}` GiB",
        "",
    ]
    if result.feasible:
        lines.extend([
            "## Schedule",
            "",
            f"- Checkpoints: `{s.get('num_checkpoints')}`",
            f"- GPU checkpoints: `{s.get('num_gpu_checkpoints')}`",
            f"- CPU offload checkpoints: `{s.get('num_cpu_offload_checkpoints')}`",
            f"- Objective: `{s.get('objective_value')}`",
            f"- Exposed activation communication: `{s.get('exposed_activation_comm_ms')}` ms",
            f"- SCIP status: `{s.get('scip_status')}`",
        ])
    else:
        lines.extend([
            "## Suggestion",
            "",
            f"`{s.get('suggestion', 'inspect_constraints')}`",
        ])
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(description="Estimate a LAZY-Train schedule from HF config")
    parser.add_argument("--model", required=True, help="HF model id or local model/config directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-batch-size", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--gpu-memory-gb", type=float, default=DEFAULT_GPU_MEMORY_GB)
    parser.add_argument("--peak-cap-gb", type=float, default=DEFAULT_PEAK_CAP_GB)
    parser.add_argument("--cpu-memory-budget-gb", type=float, default=DEFAULT_CPU_MEMORY_BUDGET_GB)
    parser.add_argument("--cpu-extra-overhead-gb", type=float, default=32.0)
    parser.add_argument("--gpu-runtime-overhead-gb", type=float, default=DEFAULT_GPU_RUNTIME_OVERHEAD_GB)
    parser.add_argument("--h2d-bandwidth-gbps", type=float, default=DEFAULT_BANDWIDTH_GBPS)
    parser.add_argument("--d2h-bandwidth-gbps", type=float, default=DEFAULT_BANDWIDTH_GBPS)
    parser.add_argument("--activation-comm-capacity-fraction", type=float, default=1.0)
    parser.add_argument("--activation-comm-window-ms-scale", type=float, default=5.0)
    parser.add_argument("--optimizer-state-mode", choices=("fp32_adam", "8bit_adam", "hybrid_8bit_adam"), default="hybrid_8bit_adam")
    parser.add_argument("--optimizer-8bit-fraction", type=float, default=0.02)
    parser.add_argument("--optimizer-block-size", type=int, default=DEFAULT_8BIT_BLOCK_SIZE)
    parser.add_argument("--layer-recompute-ms", type=float, default=20.0)
    parser.add_argument("--max-segment-layers", type=int, default=4)
    parser.add_argument("--checkpoint-penalty", type=float, default=1e-5)
    parser.add_argument("--time-limit-sec", type=float, default=30.0)
    parser.add_argument("--mip-gap", type=float, default=0.0)
    parser.add_argument("--no-param-grad-pcie", action="store_true")
    parser.add_argument("--disable-cpu-offload", action="store_true")
    parser.add_argument("--disable-zero-waste-recompute", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    return parser.parse_args()


def options_from_args(args) -> EstimateOptions:
    return EstimateOptions(
        batch_size=args.batch_size,
        min_batch_size=args.min_batch_size,
        max_seq_len=args.max_seq_len,
        dtype_bytes=args.dtype_bytes,
        gpu_memory_gb=args.gpu_memory_gb,
        peak_cap_gb=args.peak_cap_gb,
        cpu_memory_budget_gb=args.cpu_memory_budget_gb,
        cpu_extra_overhead_gb=args.cpu_extra_overhead_gb,
        gpu_runtime_overhead_gb=args.gpu_runtime_overhead_gb,
        h2d_bandwidth_gbps=args.h2d_bandwidth_gbps,
        d2h_bandwidth_gbps=args.d2h_bandwidth_gbps,
        activation_comm_capacity_fraction=args.activation_comm_capacity_fraction,
        activation_comm_window_ms_scale=args.activation_comm_window_ms_scale,
        include_param_grad_pcie=not args.no_param_grad_pcie,
        optimizer_state_mode=args.optimizer_state_mode,
        optimizer_8bit_fraction=args.optimizer_8bit_fraction,
        optimizer_block_size=args.optimizer_block_size,
        layer_recompute_ms=args.layer_recompute_ms,
        max_segment_layers=args.max_segment_layers,
        checkpoint_penalty=args.checkpoint_penalty,
        time_limit_sec=args.time_limit_sec,
        mip_gap=args.mip_gap,
        allow_cpu_offload=not args.disable_cpu_offload,
        zero_waste_recompute=not args.disable_zero_waste_recompute,
    )


def main():
    args = parse_args()
    hf_config = load_config_for_estimator(args.model, trust_remote_code=args.trust_remote_code)
    text_config = get_text_config(hf_config)
    result = estimate_with_auto_batch(text_config, options_from_args(args))
    payload = {
        "feasible": result.feasible,
        "batch_size": result.batch_size,
        "reason": result.reason,
        "summary": result.summary,
    }
    if args.format == "markdown":
        print(format_markdown(result))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
