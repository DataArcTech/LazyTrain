#!/usr/bin/env python
"""Solve a LAZY-Train activation schedule with PySCIPOpt."""

import argparse
import json
import math
from pathlib import Path

from transformers import AutoConfig

from infinity.scheduler.lazy_train import (
    save_lazy_train_schedule,
    solve_lazy_activation_schedule,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Solve LAZY-Train PySCIPOpt schedule")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--max-seq-len", type=int, required=True)
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--gpu-memory-gb", type=float, default=80.0)
    parser.add_argument("--baseline-peak-gb", type=float, default=60.4)
    parser.add_argument("--baseline-checkpoint-interval", type=int, default=4)
    parser.add_argument("--safety-margin-gb", type=float, default=4.0)
    parser.add_argument(
        "--peak-cap-gb",
        type=float,
        default=0.0,
        help="Absolute modeled GPU peak cap; overrides gpu_memory_gb - safety_margin_gb when > 0",
    )
    parser.add_argument("--max-segment-layers", type=int, default=4)
    parser.add_argument("--cpu-activation-budget-gb", type=float, default=0.0)
    parser.add_argument("--activation-h2d-bandwidth-gbps", type=float, default=12.0)
    parser.add_argument("--activation-d2h-bandwidth-gbps", type=float, default=12.0)
    parser.add_argument("--offload-exposed-fraction", type=float, default=1.0)
    parser.add_argument("--enable-overlap-aware-offload", action="store_true")
    parser.add_argument("--activation-comm-capacity-fraction", type=float, default=0.5)
    parser.add_argument("--activation-comm-window-ms-scale", type=float, default=1.0)
    parser.add_argument("--include-param-grad-pcie", action="store_true")
    parser.add_argument("--param-h2d-multiplier", type=float, default=1.0)
    parser.add_argument("--grad-d2h-multiplier", type=float, default=1.0)
    parser.add_argument("--cpu-offload-cost-ms", type=float, default=None)
    parser.add_argument("--layer-recompute-ms", type=float, default=20.0)
    parser.add_argument("--disable-cpu-offload", action="store_true")
    parser.add_argument("--disable-zero-waste-recompute", action="store_true")
    parser.add_argument("--checkpoint-penalty", type=float, default=1e-5)
    parser.add_argument("--time-limit-sec", type=float, default=30.0)
    parser.add_argument("--mip-gap", type=float, default=0.0)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def get_text_config(config):
    return getattr(config, "text_config", config)


def compute_activation_budget_bytes(
    *,
    activation_bytes: int,
    baseline_checkpoints: int,
    gpu_memory_gb: float,
    baseline_peak_gb: float,
    safety_margin_gb: float,
    peak_cap_gb: float = 0.0,
) -> int:
    """Compute the GPU activation budget used by the SCIP hard constraint."""
    baseline_checkpoint_bytes = baseline_checkpoints * activation_bytes
    if peak_cap_gb and peak_cap_gb > 0:
        extra_gb = max(0.0, peak_cap_gb - baseline_peak_gb)
    else:
        extra_gb = max(0.0, gpu_memory_gb - baseline_peak_gb - safety_margin_gb)
    return baseline_checkpoint_bytes + int(extra_gb * 1024**3)


def compute_comm_window_capacity_bytes(
    *,
    layer_costs_ms: list[float],
    bandwidth_gbps: float,
    capacity_fraction: float,
    window_ms_scale: float,
) -> list[int]:
    """Compute per-layer hidden communication capacity for overlap-aware offload."""
    safe_bandwidth = max(0.0, bandwidth_gbps)
    safe_fraction = max(0.0, capacity_fraction)
    safe_scale = max(0.0, window_ms_scale)
    return [
        int(max(0.0, cost_ms) * safe_scale / 1000.0 * safe_bandwidth * 1e9 * safe_fraction)
        for cost_ms in layer_costs_ms
    ]


def estimate_transformer_layer_param_bytes(text_config, dtype_bytes: int) -> int:
    """Estimate one transformer block's parameter bytes from HF config fields."""
    hidden_size = int(getattr(text_config, "hidden_size"))
    intermediate_size = int(getattr(text_config, "intermediate_size"))
    num_attention_heads = int(getattr(text_config, "num_attention_heads"))
    num_key_value_heads = int(
        getattr(text_config, "num_key_value_heads", num_attention_heads)
    )
    head_dim = int(getattr(text_config, "head_dim", hidden_size // num_attention_heads))
    kv_size = num_key_value_heads * head_dim

    attention_params = (
        hidden_size * hidden_size  # q_proj
        + hidden_size * kv_size  # k_proj
        + hidden_size * kv_size  # v_proj
        + hidden_size * hidden_size  # o_proj
    )
    mlp_params = 3 * hidden_size * intermediate_size
    norm_params = 2 * hidden_size
    return int((attention_params + mlp_params + norm_params) * dtype_bytes)


def main():
    args = parse_args()
    hf_config = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    text_config = get_text_config(hf_config)
    num_layers = int(getattr(text_config, "num_hidden_layers"))
    hidden_size = int(getattr(text_config, "hidden_size"))

    activation_bytes = args.batch_size * args.max_seq_len * hidden_size * args.dtype_bytes
    baseline_checkpoints = math.ceil(num_layers / args.baseline_checkpoint_interval) + 1
    baseline_checkpoint_bytes = baseline_checkpoints * activation_bytes
    activation_budget_bytes = compute_activation_budget_bytes(
        activation_bytes=activation_bytes,
        baseline_checkpoints=baseline_checkpoints,
        gpu_memory_gb=args.gpu_memory_gb,
        baseline_peak_gb=args.baseline_peak_gb,
        safety_margin_gb=args.safety_margin_gb,
        peak_cap_gb=args.peak_cap_gb,
    )
    modeled_peak_cap_gb = (
        args.baseline_peak_gb
        + max(0, activation_budget_bytes - baseline_checkpoint_bytes) / 1024**3
    )

    layer_types = list(getattr(text_config, "layer_types", []) or [])
    layer_costs = []
    for i in range(num_layers):
        layer_type = layer_types[i] if i < len(layer_types) else "full_attention"
        # The exact timing is profiled by training; this cost model gives SCIP a
        # deterministic layer-level objective while accounting for hybrid layers.
        layer_costs.append(args.layer_recompute_ms * (0.7 if layer_type == "linear_attention" else 1.0))

    h2d_ms = activation_bytes / max(args.activation_h2d_bandwidth_gbps, 1e-9) / 1e9 * 1000.0
    d2h_ms = activation_bytes / max(args.activation_d2h_bandwidth_gbps, 1e-9) / 1e9 * 1000.0
    estimated_cpu_offload_cost_ms = (h2d_ms + d2h_ms) * args.offload_exposed_fraction
    cpu_offload_cost = (
        estimated_cpu_offload_cost_ms
        if args.cpu_offload_cost_ms is None
        else args.cpu_offload_cost_ms
    )
    d2h_window_capacity_bytes = None
    h2d_window_capacity_bytes = None
    if args.enable_overlap_aware_offload:
        d2h_window_capacity_bytes = compute_comm_window_capacity_bytes(
            layer_costs_ms=layer_costs,
            bandwidth_gbps=args.activation_d2h_bandwidth_gbps,
            capacity_fraction=args.activation_comm_capacity_fraction,
            window_ms_scale=args.activation_comm_window_ms_scale,
        )
        h2d_window_capacity_bytes = compute_comm_window_capacity_bytes(
            layer_costs_ms=layer_costs,
            bandwidth_gbps=args.activation_h2d_bandwidth_gbps,
            capacity_fraction=args.activation_comm_capacity_fraction,
            window_ms_scale=args.activation_comm_window_ms_scale,
        )
    mandatory_d2h_window_bytes = None
    mandatory_h2d_window_bytes = None
    estimated_layer_param_bytes = estimate_transformer_layer_param_bytes(
        text_config, args.dtype_bytes
    )
    if args.include_param_grad_pcie:
        mandatory_h2d_window_bytes = [
            int(estimated_layer_param_bytes * max(0.0, args.param_h2d_multiplier))
            for _ in range(num_layers)
        ]
        mandatory_d2h_window_bytes = [
            int(estimated_layer_param_bytes * max(0.0, args.grad_d2h_multiplier))
            for _ in range(num_layers)
        ]
    cpu_activation_budget_bytes = (
        None
        if args.cpu_activation_budget_gb <= 0
        else int(args.cpu_activation_budget_gb * 1024**3)
    )

    schedule = solve_lazy_activation_schedule(
        num_layers=num_layers,
        activation_bytes=activation_bytes,
        activation_budget_bytes=activation_budget_bytes,
        layer_recompute_costs=layer_costs,
        max_segment_layers=args.max_segment_layers,
        cpu_activation_budget_bytes=cpu_activation_budget_bytes,
        cpu_offload_cost=cpu_offload_cost,
        d2h_window_capacity_bytes=d2h_window_capacity_bytes,
        h2d_window_capacity_bytes=h2d_window_capacity_bytes,
        mandatory_d2h_window_bytes=mandatory_d2h_window_bytes,
        mandatory_h2d_window_bytes=mandatory_h2d_window_bytes,
        d2h_bandwidth_gbps=args.activation_d2h_bandwidth_gbps,
        h2d_bandwidth_gbps=args.activation_h2d_bandwidth_gbps,
        allow_cpu_offload=not args.disable_cpu_offload,
        skip_block_tail_recompute=not args.disable_zero_waste_recompute,
        checkpoint_penalty=args.checkpoint_penalty,
        time_limit_sec=args.time_limit_sec,
        mip_gap=args.mip_gap,
    )

    metadata = dict(schedule.metadata)
    metadata.update({
        "model": args.model,
        "batch_size": args.batch_size,
        "max_seq_len": args.max_seq_len,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dtype_bytes": args.dtype_bytes,
        "gpu_memory_gb": args.gpu_memory_gb,
        "baseline_peak_gb": args.baseline_peak_gb,
        "baseline_checkpoint_interval": args.baseline_checkpoint_interval,
        "baseline_checkpoints": baseline_checkpoints,
        "baseline_checkpoint_bytes": baseline_checkpoint_bytes,
        "safety_margin_gb": args.safety_margin_gb,
        "peak_cap_gb": args.peak_cap_gb,
        "modeled_peak_cap_gb": modeled_peak_cap_gb,
        "activation_budget_gb": activation_budget_bytes / 1024**3,
        "cpu_activation_budget_gb": args.cpu_activation_budget_gb,
        "activation_h2d_bandwidth_gbps": args.activation_h2d_bandwidth_gbps,
        "activation_d2h_bandwidth_gbps": args.activation_d2h_bandwidth_gbps,
        "offload_exposed_fraction": args.offload_exposed_fraction,
        "enable_overlap_aware_offload": args.enable_overlap_aware_offload,
        "activation_comm_capacity_fraction": args.activation_comm_capacity_fraction,
        "activation_comm_window_ms_scale": args.activation_comm_window_ms_scale,
        "include_param_grad_pcie": args.include_param_grad_pcie,
        "estimated_layer_param_bytes": estimated_layer_param_bytes,
        "estimated_layer_param_gb": estimated_layer_param_bytes / 1024**3,
        "param_h2d_multiplier": args.param_h2d_multiplier,
        "grad_d2h_multiplier": args.grad_d2h_multiplier,
        "d2h_window_capacity_gb": (
            sum(d2h_window_capacity_bytes) / 1024**3
            if d2h_window_capacity_bytes is not None
            else None
        ),
        "h2d_window_capacity_gb": (
            sum(h2d_window_capacity_bytes) / 1024**3
            if h2d_window_capacity_bytes is not None
            else None
        ),
        "mandatory_d2h_window_gb": (
            sum(mandatory_d2h_window_bytes) / 1024**3
            if mandatory_d2h_window_bytes is not None
            else None
        ),
        "mandatory_h2d_window_gb": (
            sum(mandatory_h2d_window_bytes) / 1024**3
            if mandatory_h2d_window_bytes is not None
            else None
        ),
        "estimated_h2d_ms_per_activation": h2d_ms,
        "estimated_d2h_ms_per_activation": d2h_ms,
        "estimated_cpu_offload_cost_ms": estimated_cpu_offload_cost_ms,
        "cpu_offload_cost_ms": cpu_offload_cost,
        "layer_recompute_ms": args.layer_recompute_ms,
        "disable_cpu_offload": args.disable_cpu_offload,
        "disable_zero_waste_recompute": args.disable_zero_waste_recompute,
        "layer_costs": layer_costs,
    })
    schedule = type(schedule)(
        version=schedule.version,
        num_layers=schedule.num_layers,
        checkpoints=schedule.checkpoints,
        skip_block_tail_recompute=schedule.skip_block_tail_recompute,
        activation_policy=schedule.activation_policy,
        objective_value=schedule.objective_value,
        metadata=metadata,
    )

    save_lazy_train_schedule(schedule, args.output)
    summary = {
        "output": str(Path(args.output).resolve()),
        "num_layers": num_layers,
        "num_checkpoints": len(schedule.checkpoints),
        "num_blocks": len(schedule.checkpoints) - 1,
        "num_gpu_checkpoints": schedule.metadata.get("num_gpu_checkpoints"),
        "num_cpu_offload_checkpoints": schedule.metadata.get("num_cpu_offload_checkpoints"),
        "checkpoints": schedule.checkpoints,
        "objective_value": schedule.objective_value,
        "activation_budget_gb": activation_budget_bytes / 1024**3,
        "modeled_peak_cap_gb": modeled_peak_cap_gb,
        "peak_cap_gb": args.peak_cap_gb,
        "cpu_offload_cost_ms": cpu_offload_cost,
        "overlap_aware_offload": schedule.metadata.get("overlap_aware_offload"),
        "exposed_activation_comm_ms": schedule.metadata.get("exposed_activation_comm_ms"),
        "mandatory_exposed_comm_ms": schedule.metadata.get("mandatory_exposed_comm_ms"),
        "mandatory_d2h_window_gb": metadata.get("mandatory_d2h_window_gb"),
        "mandatory_h2d_window_gb": metadata.get("mandatory_h2d_window_gb"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
