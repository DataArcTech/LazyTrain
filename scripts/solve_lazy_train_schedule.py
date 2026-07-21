#!/usr/bin/env python
"""Solve a LAZY-Train activation schedule with PySCIPOpt."""

import argparse
import json
import math
from pathlib import Path

from transformers import AutoConfig

from infinity.optimizer_8bit import (
    DEFAULT_8BIT_BLOCK_SIZE,
    estimate_adamw_state_bytes,
)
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
    parser.add_argument(
        "--nvme-activation-budget-gb",
        type=float,
        default=0.0,
        help="Persistent NVMe activation offload budget; disabled when <= 0",
    )
    parser.add_argument(
        "--cpu-memory-budget-gb",
        type=float,
        default=0.0,
        help="Total CPU budget for params + grads + optimizer states + CPU activations; disabled when <= 0",
    )
    parser.add_argument(
        "--optimizer-state-mode",
        choices=("fp32_adam", "8bit_adam", "hybrid_8bit_adam"),
        default="fp32_adam",
    )
    parser.add_argument("--optimizer-block-size", type=int, default=DEFAULT_8BIT_BLOCK_SIZE)
    parser.add_argument(
        "--optimizer-8bit-fraction",
        type=float,
        default=-1.0,
        help="Fraction of parameters assigned to 8-bit optimizer state; negative lets the throughput model choose it for hybrid_8bit_adam",
    )
    parser.add_argument("--optimizer-alpha-step-sec", type=float, default=119.18)
    parser.add_argument("--optimizer-fast-grad-clip-saving-sec", type=float, default=18.0)
    parser.add_argument("--optimizer-full-8bit-extra-step-sec", type=float, default=123.0)
    parser.add_argument("--optimizer-max-8bit-fraction", type=float, default=1.0)
    parser.add_argument("--cpu-extra-overhead-gb", type=float, default=0.0)
    parser.add_argument("--activation-h2d-bandwidth-gbps", type=float, default=12.0)
    parser.add_argument("--activation-d2h-bandwidth-gbps", type=float, default=12.0)
    parser.add_argument("--nvme-read-bandwidth-gbps", type=float, default=6.0)
    parser.add_argument("--nvme-write-bandwidth-gbps", type=float, default=5.0)
    parser.add_argument(
        "--nvme-transfer-mode",
        choices=("gds", "cpu_staging"),
        default="gds",
        help="NVMe activation path used for metadata and communication interpretation",
    )
    parser.add_argument("--offload-exposed-fraction", type=float, default=1.0)
    parser.add_argument("--enable-overlap-aware-offload", action="store_true")
    parser.add_argument("--enable-overlap-aware-nvme", action="store_true")
    parser.add_argument("--activation-comm-capacity-fraction", type=float, default=0.5)
    parser.add_argument("--activation-comm-window-ms-scale", type=float, default=1.0)
    parser.add_argument("--nvme-comm-capacity-fraction", type=float, default=0.5)
    parser.add_argument("--nvme-comm-window-ms-scale", type=float, default=1.0)
    parser.add_argument("--include-param-grad-pcie", action="store_true")
    parser.add_argument("--param-h2d-multiplier", type=float, default=1.0)
    parser.add_argument("--grad-d2h-multiplier", type=float, default=1.0)
    parser.add_argument("--cpu-offload-cost-ms", type=float, default=None)
    parser.add_argument("--nvme-offload-cost-ms", type=float, default=None)
    parser.add_argument(
        "--hidden-cpu-offload-tiebreak-ms",
        type=float,
        default=0.0,
        help="Secondary objective for hidden CPU activation transfers; keep tiny so recompute and exposed communication remain primary",
    )
    parser.add_argument(
        "--hidden-nvme-offload-tiebreak-ms",
        type=float,
        default=0.0,
        help="Secondary objective for hidden NVMe activation transfers; use a tiny positive value to prefer CPU over NVMe when primary objective ties",
    )
    parser.add_argument(
        "--reference-schedule",
        default="",
        help="Optional schedule JSON whose selected_edges/checkpoints are used as a secondary tie-break reference",
    )
    parser.add_argument(
        "--reference-edge-tiebreak-ms",
        type=float,
        default=0.0,
        help="Secondary objective for deviating from reference schedule edges; keep tiny so modeled recompute and exposed communication remain primary",
    )
    parser.add_argument(
        "--lock-reference-edges",
        action="store_true",
        help="Force the solved schedule to use the reference schedule's block edges; useful for tier-placement-only NVMe variants",
    )
    parser.add_argument(
        "--lock-reference-gpu-checkpoints",
        action="store_true",
        help="Force the solved schedule to keep the reference schedule's GPU checkpoint boundaries",
    )
    parser.add_argument("--layer-recompute-ms", type=float, default=20.0)
    parser.add_argument("--disable-cpu-offload", action="store_true")
    parser.add_argument("--enable-nvme-offload", action="store_true")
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


def estimate_optimizer_state_bytes(
    num_params: int,
    *,
    mode: str = "fp32_adam",
    block_size: int = DEFAULT_8BIT_BLOCK_SIZE,
    eight_bit_fraction: float = 1.0,
) -> int:
    """Expose optimizer-state memory estimation for scheduler tests and reports."""
    return estimate_adamw_state_bytes(
        num_params,
        mode=mode,
        block_size=block_size,
        eight_bit_fraction=eight_bit_fraction,
    )


def solve_hybrid_optimizer_fraction(
    *,
    alpha_step_sec: float,
    fast_grad_clip_saving_sec: float,
    full_8bit_extra_step_sec: float,
    max_fraction: float,
) -> dict:
    """Choose the largest 8-bit fraction that does not exceed alpha step time."""
    max_fraction = min(1.0, max(0.0, max_fraction))
    if full_8bit_extra_step_sec <= 0:
        return {
            "eight_bit_fraction": max_fraction,
            "estimated_step_sec": max(0.0, alpha_step_sec - fast_grad_clip_saving_sec),
            "solver": "closed_form",
        }

    try:
        from pyscipopt import Model

        model = Model("hybrid_optimizer_fraction")
        model.hideOutput()
        fraction = model.addVar("eight_bit_fraction", lb=0.0, ub=max_fraction)
        estimated_step_sec = alpha_step_sec - fast_grad_clip_saving_sec + (
            full_8bit_extra_step_sec * fraction
        )
        model.addCons(estimated_step_sec <= alpha_step_sec)
        model.setObjective(fraction, "maximize")
        model.optimize()
        selected_fraction = float(model.getVal(fraction))
        solver = "pyscipopt"
    except Exception:
        selected_fraction = min(max_fraction, fast_grad_clip_saving_sec / full_8bit_extra_step_sec)
        solver = "closed_form"

    estimated_step = alpha_step_sec - fast_grad_clip_saving_sec + (
        full_8bit_extra_step_sec * selected_fraction
    )
    return {
        "eight_bit_fraction": selected_fraction,
        "estimated_step_sec": estimated_step,
        "solver": solver,
    }


def estimate_model_param_count(text_config) -> int:
    """Estimate trainable language-model parameters from a HuggingFace text config."""
    hidden_size = int(getattr(text_config, "hidden_size"))
    vocab_size = int(getattr(text_config, "vocab_size"))
    num_layers = int(getattr(text_config, "num_hidden_layers"))
    intermediate_size = int(getattr(text_config, "intermediate_size"))
    num_attention_heads = int(getattr(text_config, "num_attention_heads"))
    num_key_value_heads = int(
        getattr(text_config, "num_key_value_heads", num_attention_heads)
    )
    head_dim = int(getattr(text_config, "head_dim", hidden_size // num_attention_heads))
    kv_size = num_key_value_heads * head_dim

    attention_params = (
        hidden_size * hidden_size
        + hidden_size * kv_size
        + hidden_size * kv_size
        + hidden_size * hidden_size
    )
    mlp_params = 3 * hidden_size * intermediate_size
    layer_norm_params = 2 * hidden_size
    per_layer_params = attention_params + mlp_params + layer_norm_params

    embedding_params = vocab_size * hidden_size
    final_norm_params = hidden_size
    lm_head_params = 0 if bool(getattr(text_config, "tie_word_embeddings", False)) else vocab_size * hidden_size
    return int(embedding_params + num_layers * per_layer_params + final_norm_params + lm_head_params)


def compute_cpu_activation_budget_bytes(
    *,
    cpu_memory_budget_gb: float,
    num_params: int,
    param_dtype_bytes: int,
    optimizer_state_mode: str,
    optimizer_block_size: int = DEFAULT_8BIT_BLOCK_SIZE,
    optimizer_8bit_fraction: float = 1.0,
    cpu_extra_overhead_gb: float = 0.0,
) -> int:
    """Derive CPU activation budget after params, grads, and optimizer states."""
    if cpu_memory_budget_gb <= 0:
        return 0
    total_budget = int(cpu_memory_budget_gb * 1024**3)
    param_bytes = int(num_params) * int(param_dtype_bytes)
    grad_bytes = param_bytes
    optimizer_bytes = estimate_adamw_state_bytes(
        int(num_params),
        mode=optimizer_state_mode,
        block_size=optimizer_block_size,
        eight_bit_fraction=optimizer_8bit_fraction,
    )
    overhead_bytes = int(max(0.0, cpu_extra_overhead_gb) * 1024**3)
    return max(0, total_budget - param_bytes - grad_bytes - optimizer_bytes - overhead_bytes)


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
    nvme_read_ms = activation_bytes / max(args.nvme_read_bandwidth_gbps, 1e-9) / 1e9 * 1000.0
    nvme_write_ms = activation_bytes / max(args.nvme_write_bandwidth_gbps, 1e-9) / 1e9 * 1000.0
    estimated_cpu_offload_cost_ms = (h2d_ms + d2h_ms) * args.offload_exposed_fraction
    if args.nvme_transfer_mode == "gds":
        estimated_nvme_total_offload_cost_ms = (
            max(d2h_ms, nvme_write_ms) + max(h2d_ms, nvme_read_ms)
        ) * args.offload_exposed_fraction
    else:
        estimated_nvme_total_offload_cost_ms = (
            d2h_ms + nvme_write_ms + nvme_read_ms + h2d_ms
        ) * args.offload_exposed_fraction
    estimated_nvme_storage_offload_cost_ms = (
        nvme_read_ms + nvme_write_ms
    ) * args.offload_exposed_fraction
    cpu_offload_cost = (
        estimated_cpu_offload_cost_ms
        if args.cpu_offload_cost_ms is None
        else args.cpu_offload_cost_ms
    )
    estimated_nvme_offload_cost_ms = (
        estimated_nvme_storage_offload_cost_ms
        if args.enable_overlap_aware_offload
        else estimated_nvme_total_offload_cost_ms
    )
    nvme_offload_cost = (
        estimated_nvme_offload_cost_ms
        if args.nvme_offload_cost_ms is None
        else args.nvme_offload_cost_ms
    )
    d2h_window_capacity_bytes = None
    h2d_window_capacity_bytes = None
    nvme_write_window_capacity_bytes = None
    nvme_read_window_capacity_bytes = None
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
    if args.enable_overlap_aware_nvme:
        nvme_write_window_capacity_bytes = compute_comm_window_capacity_bytes(
            layer_costs_ms=layer_costs,
            bandwidth_gbps=args.nvme_write_bandwidth_gbps,
            capacity_fraction=args.nvme_comm_capacity_fraction,
            window_ms_scale=args.nvme_comm_window_ms_scale,
        )
        nvme_read_window_capacity_bytes = compute_comm_window_capacity_bytes(
            layer_costs_ms=layer_costs,
            bandwidth_gbps=args.nvme_read_bandwidth_gbps,
            capacity_fraction=args.nvme_comm_capacity_fraction,
            window_ms_scale=args.nvme_comm_window_ms_scale,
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
    reference_edges = None
    reference_gpu_checkpoints = None
    if args.reference_schedule:
        reference_payload = json.loads(Path(args.reference_schedule).read_text())
        reference_edges = reference_payload.get("metadata", {}).get("selected_edges")
        if not reference_edges:
            reference_checkpoints = reference_payload.get("checkpoints", [])
            reference_edges = list(zip(reference_checkpoints[:-1], reference_checkpoints[1:]))
        reference_policy = reference_payload.get("activation_policy", {})
        reference_gpu_checkpoints = [
            int(boundary)
            for boundary, policy in reference_policy.items()
            if policy == "checkpoint_gpu"
        ]
    estimated_model_params = estimate_model_param_count(text_config)
    optimizer_fraction_result = None
    optimizer_8bit_fraction = args.optimizer_8bit_fraction
    if args.optimizer_state_mode == "fp32_adam":
        optimizer_8bit_fraction = 0.0
    elif args.optimizer_state_mode == "8bit_adam":
        optimizer_8bit_fraction = 1.0
    elif optimizer_8bit_fraction < 0.0:
        optimizer_fraction_result = solve_hybrid_optimizer_fraction(
            alpha_step_sec=args.optimizer_alpha_step_sec,
            fast_grad_clip_saving_sec=args.optimizer_fast_grad_clip_saving_sec,
            full_8bit_extra_step_sec=args.optimizer_full_8bit_extra_step_sec,
            max_fraction=args.optimizer_max_8bit_fraction,
        )
        optimizer_8bit_fraction = optimizer_fraction_result["eight_bit_fraction"]
    optimizer_8bit_fraction = min(1.0, max(0.0, optimizer_8bit_fraction))
    estimated_optimizer_state_bytes = estimate_adamw_state_bytes(
        estimated_model_params,
        mode=args.optimizer_state_mode,
        block_size=args.optimizer_block_size,
        eight_bit_fraction=optimizer_8bit_fraction,
    )
    derived_cpu_activation_budget_bytes = compute_cpu_activation_budget_bytes(
        cpu_memory_budget_gb=args.cpu_memory_budget_gb,
        num_params=estimated_model_params,
        param_dtype_bytes=args.dtype_bytes,
        optimizer_state_mode=args.optimizer_state_mode,
        optimizer_block_size=args.optimizer_block_size,
        optimizer_8bit_fraction=optimizer_8bit_fraction,
        cpu_extra_overhead_gb=args.cpu_extra_overhead_gb,
    )
    cpu_activation_budget_bytes = None
    if args.cpu_activation_budget_gb > 0:
        cpu_activation_budget_bytes = int(args.cpu_activation_budget_gb * 1024**3)
    elif args.cpu_memory_budget_gb > 0:
        cpu_activation_budget_bytes = derived_cpu_activation_budget_bytes
    nvme_activation_budget_bytes = None
    if args.nvme_activation_budget_gb > 0:
        nvme_activation_budget_bytes = int(args.nvme_activation_budget_gb * 1024**3)

    schedule = solve_lazy_activation_schedule(
        num_layers=num_layers,
        activation_bytes=activation_bytes,
        activation_budget_bytes=activation_budget_bytes,
        layer_recompute_costs=layer_costs,
        max_segment_layers=args.max_segment_layers,
        cpu_activation_budget_bytes=cpu_activation_budget_bytes,
        nvme_activation_budget_bytes=nvme_activation_budget_bytes,
        cpu_offload_cost=cpu_offload_cost,
        nvme_offload_cost=nvme_offload_cost,
        hidden_cpu_offload_tiebreak_ms=args.hidden_cpu_offload_tiebreak_ms,
        hidden_nvme_offload_tiebreak_ms=args.hidden_nvme_offload_tiebreak_ms,
        d2h_window_capacity_bytes=d2h_window_capacity_bytes,
        h2d_window_capacity_bytes=h2d_window_capacity_bytes,
        nvme_write_window_capacity_bytes=nvme_write_window_capacity_bytes,
        nvme_read_window_capacity_bytes=nvme_read_window_capacity_bytes,
        mandatory_d2h_window_bytes=mandatory_d2h_window_bytes,
        mandatory_h2d_window_bytes=mandatory_h2d_window_bytes,
        d2h_bandwidth_gbps=args.activation_d2h_bandwidth_gbps,
        h2d_bandwidth_gbps=args.activation_h2d_bandwidth_gbps,
        nvme_write_bandwidth_gbps=args.nvme_write_bandwidth_gbps,
        nvme_read_bandwidth_gbps=args.nvme_read_bandwidth_gbps,
        nvme_transfer_mode=args.nvme_transfer_mode,
        allow_cpu_offload=not args.disable_cpu_offload,
        allow_nvme_offload=args.enable_nvme_offload,
        skip_block_tail_recompute=not args.disable_zero_waste_recompute,
        checkpoint_penalty=args.checkpoint_penalty,
        reference_edges=reference_edges,
        reference_edge_tiebreak_ms=args.reference_edge_tiebreak_ms,
        locked_edges=reference_edges if args.lock_reference_edges else None,
        locked_gpu_checkpoints=(
            reference_gpu_checkpoints if args.lock_reference_gpu_checkpoints else None
        ),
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
        "nvme_activation_budget_gb": args.nvme_activation_budget_gb,
        "cpu_memory_budget_gb": args.cpu_memory_budget_gb,
        "cpu_extra_overhead_gb": args.cpu_extra_overhead_gb,
        "optimizer_state_mode": args.optimizer_state_mode,
        "optimizer_block_size": args.optimizer_block_size,
        "optimizer_8bit_fraction": optimizer_8bit_fraction,
        "optimizer_fraction_result": optimizer_fraction_result,
        "optimizer_alpha_step_sec": args.optimizer_alpha_step_sec,
        "optimizer_fast_grad_clip_saving_sec": args.optimizer_fast_grad_clip_saving_sec,
        "optimizer_full_8bit_extra_step_sec": args.optimizer_full_8bit_extra_step_sec,
        "optimizer_max_8bit_fraction": args.optimizer_max_8bit_fraction,
        "estimated_model_params": estimated_model_params,
        "estimated_param_bytes": estimated_model_params * args.dtype_bytes,
        "estimated_grad_bytes": estimated_model_params * args.dtype_bytes,
        "estimated_optimizer_state_bytes": estimated_optimizer_state_bytes,
        "estimated_optimizer_state_gb": estimated_optimizer_state_bytes / 1024**3,
        "estimated_hybrid_step_sec": (
            args.optimizer_alpha_step_sec
            - args.optimizer_fast_grad_clip_saving_sec
            + args.optimizer_full_8bit_extra_step_sec * optimizer_8bit_fraction
        ),
        "derived_cpu_activation_budget_bytes": derived_cpu_activation_budget_bytes,
        "derived_cpu_activation_budget_gb": derived_cpu_activation_budget_bytes / 1024**3,
        "activation_h2d_bandwidth_gbps": args.activation_h2d_bandwidth_gbps,
        "activation_d2h_bandwidth_gbps": args.activation_d2h_bandwidth_gbps,
        "nvme_read_bandwidth_gbps": args.nvme_read_bandwidth_gbps,
        "nvme_write_bandwidth_gbps": args.nvme_write_bandwidth_gbps,
        "nvme_transfer_mode": args.nvme_transfer_mode,
        "offload_exposed_fraction": args.offload_exposed_fraction,
        "enable_overlap_aware_offload": args.enable_overlap_aware_offload,
        "enable_overlap_aware_nvme": args.enable_overlap_aware_nvme,
        "activation_comm_capacity_fraction": args.activation_comm_capacity_fraction,
        "activation_comm_window_ms_scale": args.activation_comm_window_ms_scale,
        "nvme_comm_capacity_fraction": args.nvme_comm_capacity_fraction,
        "nvme_comm_window_ms_scale": args.nvme_comm_window_ms_scale,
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
        "nvme_write_window_capacity_gb": (
            sum(nvme_write_window_capacity_bytes) / 1024**3
            if nvme_write_window_capacity_bytes is not None
            else None
        ),
        "nvme_read_window_capacity_gb": (
            sum(nvme_read_window_capacity_bytes) / 1024**3
            if nvme_read_window_capacity_bytes is not None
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
        "estimated_nvme_read_ms_per_activation": nvme_read_ms,
        "estimated_nvme_write_ms_per_activation": nvme_write_ms,
        "estimated_cpu_offload_cost_ms": estimated_cpu_offload_cost_ms,
        "estimated_nvme_total_offload_cost_ms": estimated_nvme_total_offload_cost_ms,
        "estimated_nvme_storage_offload_cost_ms": estimated_nvme_storage_offload_cost_ms,
        "estimated_nvme_offload_cost_ms": estimated_nvme_offload_cost_ms,
        "cpu_offload_cost_ms": cpu_offload_cost,
        "nvme_offload_cost_ms": nvme_offload_cost,
        "hidden_cpu_offload_tiebreak_ms": args.hidden_cpu_offload_tiebreak_ms,
        "hidden_nvme_offload_tiebreak_ms": args.hidden_nvme_offload_tiebreak_ms,
        "reference_schedule": args.reference_schedule,
        "reference_edge_tiebreak_ms": args.reference_edge_tiebreak_ms,
        "lock_reference_edges": args.lock_reference_edges,
        "lock_reference_gpu_checkpoints": args.lock_reference_gpu_checkpoints,
        "nvme_pcie_path": (
            "gpu_nvme_direct_dma"
            if args.nvme_transfer_mode == "gds"
            else "gpu_cpu_staging_then_cpu_nvme"
        ),
        "layer_recompute_ms": args.layer_recompute_ms,
        "disable_cpu_offload": args.disable_cpu_offload,
        "enable_nvme_offload": args.enable_nvme_offload,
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
        "num_nvme_offload_checkpoints": schedule.metadata.get("num_nvme_offload_checkpoints"),
        "checkpoints": schedule.checkpoints,
        "objective_value": schedule.objective_value,
        "activation_budget_gb": activation_budget_bytes / 1024**3,
        "cpu_activation_budget_gb": (
            cpu_activation_budget_bytes / 1024**3
            if cpu_activation_budget_bytes is not None
            else None
        ),
        "nvme_activation_budget_gb": (
            nvme_activation_budget_bytes / 1024**3
            if nvme_activation_budget_bytes is not None
            else None
        ),
        "modeled_peak_cap_gb": modeled_peak_cap_gb,
        "peak_cap_gb": args.peak_cap_gb,
        "optimizer_state_mode": args.optimizer_state_mode,
        "optimizer_8bit_fraction": optimizer_8bit_fraction,
        "estimated_optimizer_state_gb": estimated_optimizer_state_bytes / 1024**3,
        "estimated_hybrid_step_sec": metadata.get("estimated_hybrid_step_sec"),
        "derived_cpu_activation_budget_gb": derived_cpu_activation_budget_bytes / 1024**3,
        "cpu_offload_cost_ms": cpu_offload_cost,
        "nvme_offload_cost_ms": nvme_offload_cost,
        "hidden_cpu_offload_tiebreak_ms": args.hidden_cpu_offload_tiebreak_ms,
        "hidden_nvme_offload_tiebreak_ms": args.hidden_nvme_offload_tiebreak_ms,
        "reference_schedule": args.reference_schedule,
        "reference_edge_tiebreak_ms": args.reference_edge_tiebreak_ms,
        "lock_reference_edges": args.lock_reference_edges,
        "lock_reference_gpu_checkpoints": args.lock_reference_gpu_checkpoints,
        "nvme_transfer_mode": args.nvme_transfer_mode,
        "overlap_aware_offload": schedule.metadata.get("overlap_aware_offload"),
        "nvme_overlap_aware_offload": schedule.metadata.get("nvme_overlap_aware_offload"),
        "exposed_activation_comm_ms": schedule.metadata.get("exposed_activation_comm_ms"),
        "exposed_nvme_comm_ms": schedule.metadata.get("exposed_nvme_comm_ms"),
        "mandatory_exposed_comm_ms": schedule.metadata.get("mandatory_exposed_comm_ms"),
        "mandatory_d2h_window_gb": metadata.get("mandatory_d2h_window_gb"),
        "mandatory_h2d_window_gb": metadata.get("mandatory_h2d_window_gb"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
