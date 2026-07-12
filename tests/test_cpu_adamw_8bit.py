"""Tests for LazyTrain CPU-side 8-bit AdamW optimizer."""

import torch

from examples.sft.train import fast_clip_grad_norm_
from infinity.optimizer_8bit import (
    CPUAdamW8bit,
    HybridCPUAdamW8bit,
    estimate_adamw_state_bytes,
    select_8bit_named_parameters,
)


def test_cpu_adamw_8bit_updates_parameter_and_keeps_quantized_state():
    param = torch.tensor([1.0, -2.0, 0.5, -0.25], dtype=torch.float32)
    param.grad = torch.tensor([1.0, -2.0, 0.5, -0.25], dtype=torch.float32)

    optimizer = CPUAdamW8bit(
        [param],
        lr=0.1,
        betas=(0.0, 0.0),
        eps=1e-8,
        weight_decay=0.0,
        block_size=2,
    )

    optimizer.step()

    expected = torch.tensor([0.9, -1.9, 0.4, -0.15], dtype=torch.float32)
    assert torch.allclose(param, expected, atol=1e-5)

    state = optimizer.state[param]
    assert state["exp_avg_q"].dtype == torch.int8
    assert state["exp_avg_sq_q"].dtype == torch.uint8
    assert state["exp_avg_scale"].dtype == torch.float32
    assert state["exp_avg_sq_scale"].dtype == torch.float32
    assert state["step"] == 1


def test_cpu_adamw_8bit_zero_grad_matches_torch_optimizer_api():
    param = torch.tensor([1.0, 2.0], dtype=torch.float32)
    param.grad = torch.ones_like(param)
    optimizer = CPUAdamW8bit([param], lr=0.1)

    optimizer.zero_grad()

    assert param.grad is None


def test_estimate_adamw_state_bytes_compares_fp32_and_8bit_modes():
    assert estimate_adamw_state_bytes(1024, mode="fp32_adam") == 8192

    eight_bit = estimate_adamw_state_bytes(1024, mode="8bit_adam", block_size=256)
    assert eight_bit == 1024 * 2 + 4 * 2 * 4
    assert eight_bit < estimate_adamw_state_bytes(1024, mode="fp32_adam")


def test_fused_cpu_adamw_8bit_matches_python_reference_for_two_steps():
    initial = torch.linspace(-1.0, 1.0, steps=17, dtype=torch.float32)
    grads = [
        torch.linspace(0.5, -0.25, steps=17, dtype=torch.float32),
        torch.linspace(-0.1, 0.3, steps=17, dtype=torch.float32),
    ]

    param_ref = initial.clone()
    param_fused = initial.clone()
    kwargs = dict(
        lr=0.01,
        betas=(0.8, 0.95),
        eps=1e-6,
        weight_decay=0.02,
        block_size=5,
    )
    opt_ref = CPUAdamW8bit([param_ref], fused=False, **kwargs)
    opt_fused = CPUAdamW8bit([param_fused], fused=True, **kwargs)

    assert opt_fused.fused_available

    for grad in grads:
        param_ref.grad = grad.clone()
        param_fused.grad = grad.clone()
        opt_ref.step()
        opt_fused.step()

    assert torch.allclose(param_fused, param_ref, atol=2e-6, rtol=2e-6)

    state = opt_fused.state[param_fused]
    assert state["exp_avg_q"].dtype == torch.int8
    assert state["exp_avg_sq_q"].dtype == torch.uint8


def test_fused_cpu_adamw_8bit_supports_bfloat16_params_and_grads():
    param = torch.linspace(-1.0, 1.0, steps=33, dtype=torch.bfloat16)
    param.grad = torch.linspace(0.25, -0.5, steps=33, dtype=torch.bfloat16)

    optimizer = CPUAdamW8bit(
        [param],
        lr=0.01,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.0,
        block_size=8,
        fused=True,
    )
    optimizer.step()

    state = optimizer.state[param]
    assert state["fused_backend"]
    assert optimizer.fused_param_updates == 1
    assert param.dtype == torch.bfloat16
    assert state["exp_avg_q"].numel() == param.numel()


def test_fused_cpu_adamw_8bit_clips_grad_norm_like_torch():
    param1 = torch.ones(4, dtype=torch.float32)
    param2 = torch.ones(3, dtype=torch.float32)
    param1.grad = torch.tensor([3.0, 4.0, 0.0, 0.0], dtype=torch.float32)
    param2.grad = torch.tensor([0.0, 12.0, 0.0], dtype=torch.float32)

    optimizer = CPUAdamW8bit([param1, param2], fused=True)
    total_norm, bad_summaries = optimizer.clip_grad_norm_(
        [("p1", param1), ("p2", param2)],
        max_norm=5.0,
    )

    assert bad_summaries == []
    assert abs(total_norm - 13.0) < 1e-6
    clip_coef = 5.0 / (13.0 + 1e-6)
    assert torch.allclose(
        param1.grad,
        torch.tensor([3.0, 4.0, 0.0, 0.0]) * clip_coef,
        atol=1e-6,
    )
    assert torch.allclose(
        param2.grad,
        torch.tensor([0.0, 12.0, 0.0]) * clip_coef,
        atol=1e-6,
    )


def test_select_8bit_named_parameters_uses_largest_tensors_until_fraction():
    named_params = [
        ("small", torch.nn.Parameter(torch.zeros(2))),
        ("large", torch.nn.Parameter(torch.zeros(10))),
        ("medium", torch.nn.Parameter(torch.zeros(4))),
    ]

    selected, fast = select_8bit_named_parameters(named_params, fraction=0.5)

    assert [name for name, _ in selected] == ["large"]
    assert {name for name, _ in fast} == {"small", "medium"}


def test_hybrid_cpu_adamw_8bit_steps_fast_and_quantized_partitions():
    fast_param = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
    quant_param = torch.nn.Parameter(torch.linspace(-1.0, 1.0, steps=16, dtype=torch.float32))
    fast_param.grad = torch.ones_like(fast_param)
    quant_param.grad = torch.linspace(0.25, -0.25, steps=16, dtype=torch.float32)

    optimizer = HybridCPUAdamW8bit(
        [("fast", fast_param), ("quant", quant_param)],
        eight_bit_fraction=0.5,
        lr=0.01,
        weight_decay=0.0,
        fast_optimizer_cls=torch.optim.AdamW,
    )
    optimizer.step()

    assert optimizer.eight_bit_param_names == ["quant"]
    assert optimizer.fast_param_names == ["fast"]
    assert "exp_avg_q" in optimizer.eight_bit_optimizer.state[quant_param]
    assert optimizer.fast_optimizer.state[fast_param]["step"] == torch.tensor(1.0)
    assert not torch.equal(fast_param.detach(), torch.tensor([1.0, 2.0]))
    assert not torch.equal(quant_param.detach(), torch.linspace(-1.0, 1.0, steps=16))


def test_fast_clip_grad_norm_reports_nonfinite_without_scaling_finite_grads_to_nan():
    good = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    bad = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    good.grad = torch.tensor([3.0, 4.0], dtype=torch.float32)
    bad.grad = torch.tensor([float("nan"), 1.0], dtype=torch.float32)

    total_norm, summaries = fast_clip_grad_norm_(
        [("good", good), ("bad", bad)],
        max_norm=1.0,
    )

    assert not torch.isfinite(torch.tensor(total_norm))
    assert summaries and summaries[0].startswith("bad:")
    assert torch.allclose(good.grad, torch.tensor([3.0, 4.0]))
