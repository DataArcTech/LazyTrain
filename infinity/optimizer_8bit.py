"""CPU-side 8-bit AdamW for LazyTrain.

LazyTrain keeps trainable parameters and optimizer steps on CPU, so the
Transformers/bitsandbytes `paged_adamw_8bit` path used by LlamaFactory cannot be
plugged in directly. This optimizer keeps Adam first and second moments in a
blockwise quantized CPU representation while preserving the standard
torch.optim.Optimizer API used by the training loop.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.cpp_extension import load as load_cpp_extension


DEFAULT_8BIT_BLOCK_SIZE = 4096
VALID_OPTIMIZER_STATE_MODES = {"fp32_adam", "8bit_adam", "hybrid_8bit_adam"}
SUPPORTED_FUSED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
_FUSED_EXTENSION = None
_FUSED_EXTENSION_ERROR = None


def load_fused_adamw8bit_extension():
    """JIT-load the fused CPU AdamW 8-bit extension."""
    global _FUSED_EXTENSION, _FUSED_EXTENSION_ERROR
    if _FUSED_EXTENSION is not None:
        return _FUSED_EXTENSION
    if _FUSED_EXTENSION_ERROR is not None:
        raise _FUSED_EXTENSION_ERROR
    if os.environ.get("MEGATRAIN_DISABLE_FUSED_ADAMW8BIT") == "1":
        _FUSED_EXTENSION_ERROR = RuntimeError("fused AdamW 8-bit extension disabled by environment")
        raise _FUSED_EXTENSION_ERROR

    source = Path(__file__).resolve().parent / "csrc" / "adamw_8bit_cpu.cpp"
    python_bin = Path(sys.executable).parent
    if (python_bin / "ninja").exists():
        os.environ["PATH"] = f"{python_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    try:
        _FUSED_EXTENSION = load_cpp_extension(
            name="lazytrain_adamw8bit_cpu",
            sources=[str(source)],
            extra_cflags=["-O3", "-std=c++17", "-march=native", "-fno-math-errno"],
            verbose=os.environ.get("MEGATRAIN_VERBOSE_FUSED_BUILD") == "1",
        )
    except Exception as exc:  # pragma: no cover - depends on local compiler toolchain
        _FUSED_EXTENSION_ERROR = RuntimeError(f"failed to build fused AdamW 8-bit extension: {exc}")
        raise _FUSED_EXTENSION_ERROR from exc
    return _FUSED_EXTENSION


def estimate_adamw_state_bytes(
    num_params: int,
    *,
    mode: str = "fp32_adam",
    block_size: int = DEFAULT_8BIT_BLOCK_SIZE,
    eight_bit_fraction: float = 1.0,
) -> int:
    """Estimate AdamW moment-state bytes for a parameter count."""
    if num_params < 0:
        raise ValueError("num_params must be non-negative")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if not 0.0 <= eight_bit_fraction <= 1.0:
        raise ValueError("eight_bit_fraction must be between 0.0 and 1.0")
    if mode == "fp32_adam":
        return int(num_params) * 8
    if mode == "8bit_adam":
        num_blocks = math.ceil(int(num_params) / block_size) if num_params else 0
        # exp_avg int8 + exp_avg_sq uint8 + one FP32 scale per block per state.
        return int(num_params) * 2 + num_blocks * 2 * 4
    if mode == "hybrid_8bit_adam":
        fp32_bytes = estimate_adamw_state_bytes(num_params, mode="fp32_adam")
        eight_bit_bytes = estimate_adamw_state_bytes(
            num_params,
            mode="8bit_adam",
            block_size=block_size,
        )
        saved_bytes = round((fp32_bytes - eight_bit_bytes) * eight_bit_fraction)
        return fp32_bytes - saved_bytes
    raise ValueError(f"unknown optimizer state mode: {mode}")


def _num_blocks(numel: int, block_size: int) -> int:
    return math.ceil(numel / block_size) if numel else 0


def _pad_flat(flat: torch.Tensor, block_size: int) -> torch.Tensor:
    blocks = _num_blocks(flat.numel(), block_size)
    padded_numel = blocks * block_size
    if flat.numel() == padded_numel:
        return flat
    padded = torch.zeros(padded_numel, dtype=flat.dtype, device=flat.device)
    padded[: flat.numel()] = flat
    return padded


def _quantize_signed(tensor: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat = tensor.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.float32)

    view = _pad_flat(flat, block_size).view(-1, block_size)
    absmax = view.abs().amax(dim=1)
    scale = torch.where(absmax > 0, absmax / 127.0, torch.ones_like(absmax))
    quantized = torch.round(view / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return quantized.reshape(-1)[: flat.numel()].clone(), scale.contiguous()


def _quantize_unsigned(tensor: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat = tensor.detach().to(dtype=torch.float32, device="cpu").clamp_min_(0).reshape(-1)
    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.float32)

    view = _pad_flat(flat, block_size).view(-1, block_size)
    max_value = view.amax(dim=1)
    scale = torch.where(max_value > 0, max_value / 255.0, torch.ones_like(max_value))
    quantized = torch.round(view / scale[:, None]).clamp_(0, 255).to(torch.uint8)
    return quantized.reshape(-1)[: flat.numel()].clone(), scale.contiguous()


def _dequantize(
    quantized: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: int,
    shape: torch.Size,
) -> torch.Tensor:
    flat = quantized.to(dtype=torch.float32, device="cpu").reshape(-1)
    if flat.numel() == 0:
        return torch.empty(shape, dtype=torch.float32)
    blocks = _num_blocks(flat.numel(), block_size)
    scale = scale.to(dtype=torch.float32, device="cpu").reshape(blocks, 1)
    if flat.numel() == blocks * block_size:
        return (flat.view(blocks, block_size) * scale).view(shape)

    padded = torch.zeros(blocks * block_size, dtype=torch.float32, device="cpu")
    padded[: flat.numel()] = flat
    return (padded.view(blocks, block_size).mul_(scale).reshape(-1)[: flat.numel()]).view(shape)


def select_8bit_named_parameters(
    named_parameters: Sequence[tuple[str, torch.nn.Parameter]],
    *,
    fraction: float,
) -> tuple[list[tuple[str, torch.nn.Parameter]], list[tuple[str, torch.nn.Parameter]]]:
    """Split parameters into 8-bit and fast optimizer partitions.

    The 8-bit side uses the largest tensors first. That gives most memory saved
    per optimizer object and keeps the fast DeepSpeed path on the long tail of
    smaller tensors.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0.0 and 1.0")

    named_parameters = list(named_parameters)
    if not named_parameters or fraction <= 0.0:
        return [], named_parameters
    if fraction >= 1.0:
        return named_parameters, []

    total_numel = sum(param.numel() for _, param in named_parameters)
    target_numel = total_numel * fraction
    ranked = sorted(
        enumerate(named_parameters),
        key=lambda item: (-item[1][1].numel(), item[0]),
    )

    selected_indices = set()
    selected_numel = 0
    for index, (_, param) in ranked:
        if selected_numel >= target_numel:
            break
        selected_indices.add(index)
        selected_numel += param.numel()

    selected = [named_parameters[index] for index, _ in ranked if index in selected_indices]
    fast = [
        named_param
        for index, named_param in enumerate(named_parameters)
        if index not in selected_indices
    ]
    return selected, fast


class CPUAdamW8bit(torch.optim.Optimizer):
    """AdamW with blockwise int8/uint8 moment states on CPU."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        block_size: int = DEFAULT_8BIT_BLOCK_SIZE,
        fused: bool | None = None,
    ):
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"invalid beta1 value: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"invalid beta2 value: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"invalid weight_decay value: {weight_decay}")
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            block_size=block_size,
        )
        super().__init__(params, defaults)
        self.fused_requested = fused
        self.fused_available = False
        self.fused_param_updates = 0
        self._fused_extension = None
        if fused is not False:
            try:
                self._fused_extension = load_fused_adamw8bit_extension()
                self.fused_available = True
            except RuntimeError:
                if fused is True:
                    raise

    def _can_use_fused(self, param: torch.Tensor, grad: torch.Tensor) -> bool:
        return (
            self.fused_available
            and param.device.type == "cpu"
            and grad.device.type == "cpu"
            and param.dtype == grad.dtype
            and param.dtype in SUPPORTED_FUSED_DTYPES
            and param.is_contiguous()
            and grad.is_contiguous()
        )

    def _can_use_fused_grad_clip(self, grads: list[torch.Tensor]) -> bool:
        return (
            self.fused_available
            and all(
                grad.device.type == "cpu"
                and grad.dtype in SUPPORTED_FUSED_DTYPES
                and grad.is_contiguous()
                for grad in grads
            )
        )

    @staticmethod
    def _clip_grad_norm_python_(
        named_parameters,
        max_norm: float | None,
        max_bad_summaries: int = 8,
    ) -> tuple[float, list[str]]:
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
        return total_norm, []

    def clip_grad_norm_(
        self,
        named_parameters,
        max_norm: float | None,
        max_bad_summaries: int = 8,
    ) -> tuple[float, list[str]]:
        params_with_grads = [
            (name, param) for name, param in named_parameters if param.grad is not None
        ]
        if not params_with_grads:
            return 0.0, []

        grads = [param.grad.detach() for _, param in params_with_grads]
        if max_norm is not None and self._can_use_fused_grad_clip(grads):
            total_norm, _, is_finite = self._fused_extension.clip_grad_norm_(
                grads,
                float(max_norm),
                1e-6,
            )
            if is_finite:
                return float(total_norm), []

            bad_summaries = []
            for name, param in params_with_grads:
                if len(bad_summaries) >= max_bad_summaries:
                    break
                grad_norm = torch.linalg.vector_norm(
                    param.grad.detach(),
                    ord=2,
                    dtype=torch.float32,
                )
                grad_norm_value = float(grad_norm.item())
                if not math.isfinite(grad_norm_value):
                    bad_summaries.append(
                        f"{name}: norm={grad_norm_value}, "
                        f"shape={tuple(param.shape)}, dtype={param.grad.dtype}"
                    )
            return float(total_norm), bad_summaries

        return self._clip_grad_norm_python_(
            params_with_grads,
            max_norm,
            max_bad_summaries=max_bad_summaries,
        )

    @staticmethod
    def _init_quantized_state(param: torch.Tensor, state: dict, block_size: int) -> None:
        blocks = _num_blocks(param.numel(), block_size)
        state["exp_avg_q"] = torch.empty(param.numel(), dtype=torch.int8, device="cpu")
        state["exp_avg_scale"] = torch.empty(blocks, dtype=torch.float32, device="cpu")
        state["exp_avg_sq_q"] = torch.empty(param.numel(), dtype=torch.uint8, device="cpu")
        state["exp_avg_sq_scale"] = torch.empty(blocks, dtype=torch.float32, device="cpu")

    def _step_param_fused(
        self,
        param: torch.nn.Parameter,
        grad: torch.Tensor,
        state: dict,
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        block_size: int,
    ) -> None:
        if len(state) == 0:
            state["step"] = 1
            self._init_quantized_state(param, state, block_size)
        else:
            state["step"] += 1

        self._fused_extension.adamw8bit_step(
            param.detach(),
            grad.detach(),
            state["exp_avg_q"],
            state["exp_avg_scale"],
            state["exp_avg_sq_q"],
            state["exp_avg_sq_scale"],
            int(state["step"]),
            float(lr),
            float(beta1),
            float(beta2),
            float(eps),
            float(weight_decay),
            int(block_size),
        )
        state["fused_backend"] = True
        self.fused_param_updates += 1

    @staticmethod
    def _step_param_python(
        param: torch.nn.Parameter,
        grad: torch.Tensor,
        state: dict,
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        block_size: int,
    ) -> None:
        grad = grad.detach().to(dtype=torch.float32, device="cpu")
        if len(state) == 0:
            state["step"] = 1
            exp_avg = grad.mul(1.0 - beta1)
            exp_avg_sq = grad.square().mul_(1.0 - beta2)
        else:
            state["step"] += 1
            exp_avg = _dequantize(
                state["exp_avg_q"],
                state["exp_avg_scale"],
                block_size=block_size,
                shape=param.shape,
            )
            exp_avg_sq = _dequantize(
                state["exp_avg_sq_q"],
                state["exp_avg_sq_scale"],
                block_size=block_size,
                shape=param.shape,
            )

            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

        bias_correction1 = 1.0 - beta1 ** state["step"]
        bias_correction2 = 1.0 - beta2 ** state["step"]
        step_size = lr / bias_correction1
        denom = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2)).add_(eps)

        param_fp32 = param.detach().to(dtype=torch.float32, device="cpu")
        if weight_decay:
            param_fp32.mul_(1.0 - lr * weight_decay)
        param_fp32.addcdiv_(exp_avg, denom, value=-step_size)
        param.copy_(param_fp32.to(dtype=param.dtype))

        state["exp_avg_q"], state["exp_avg_scale"] = _quantize_signed(exp_avg, block_size)
        state["exp_avg_sq_q"], state["exp_avg_sq_scale"] = _quantize_unsigned(exp_avg_sq, block_size)
        state["fused_backend"] = False

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            block_size = group["block_size"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("CPUAdamW8bit does not support sparse gradients")

                grad = param.grad.detach()
                state = self.state[param]
                if self._can_use_fused(param, grad):
                    self._step_param_fused(
                        param,
                        grad,
                        state,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=weight_decay,
                        block_size=block_size,
                    )
                else:
                    self._step_param_python(
                        param,
                        grad,
                        state,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=weight_decay,
                        block_size=block_size,
                    )

        return loss


class HybridCPUAdamW8bit:
    """Use DeepSpeed CPUAdam for most params and 8-bit AdamW for a selected slice."""

    def __init__(
        self,
        named_parameters: Sequence[tuple[str, torch.nn.Parameter]],
        *,
        eight_bit_fraction: float,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        block_size: int = DEFAULT_8BIT_BLOCK_SIZE,
        fused: bool | None = None,
        fast_optimizer_cls=None,
    ):
        eight_bit_named, fast_named = select_8bit_named_parameters(
            named_parameters,
            fraction=eight_bit_fraction,
        )
        self.eight_bit_fraction = eight_bit_fraction
        self.eight_bit_param_names = [name for name, _ in eight_bit_named]
        self.fast_param_names = [name for name, _ in fast_named]
        self.eight_bit_numel = sum(param.numel() for _, param in eight_bit_named)
        self.fast_numel = sum(param.numel() for _, param in fast_named)
        self.fast_optimizer = None
        self.eight_bit_optimizer = None

        fast_params = [param for _, param in fast_named]
        if fast_params:
            if fast_optimizer_cls is None:
                from deepspeed.ops.adam import DeepSpeedCPUAdam

                self.fast_optimizer = DeepSpeedCPUAdam(
                    fast_params,
                    lr=lr,
                    betas=betas,
                    eps=eps,
                    weight_decay=weight_decay,
                    adamw_mode=True,
                )
            else:
                self.fast_optimizer = fast_optimizer_cls(
                    fast_params,
                    lr=lr,
                    betas=betas,
                    eps=eps,
                    weight_decay=weight_decay,
                )

        eight_bit_params = [param for _, param in eight_bit_named]
        if eight_bit_params:
            self.eight_bit_optimizer = CPUAdamW8bit(
                eight_bit_params,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                block_size=block_size,
                fused=fused,
            )

    @property
    def fused_available(self) -> bool:
        return bool(
            self.eight_bit_optimizer is not None
            and self.eight_bit_optimizer.fused_available
        )

    def step(self, closure=None):
        loss = None
        if self.fast_optimizer is not None:
            loss = self.fast_optimizer.step(closure=closure)
            closure = None
        if self.eight_bit_optimizer is not None:
            eight_bit_loss = self.eight_bit_optimizer.step(closure=closure)
            if loss is None:
                loss = eight_bit_loss
        return loss

    def zero_grad(self):
        if self.fast_optimizer is not None:
            self.fast_optimizer.zero_grad()
        if self.eight_bit_optimizer is not None:
            self.eight_bit_optimizer.zero_grad()
