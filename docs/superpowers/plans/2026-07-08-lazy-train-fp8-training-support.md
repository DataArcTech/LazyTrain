# Lazy-Train 8-bit Optimizer First, FP8 Later Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce Lazy-Train/MegaTrain full-parameter SFT memory first through 8-bit optimizer support. Keep FP8 mixed precision, especially FSDP multi-GPU + FP8 training, as a deferred backlog item rather than the current development priority.

**Architecture:** LlamaFactory's FP8 path is mainly mixed precision compute and FSDP float8 communication, not optimizer-state compression. On our current single-GPU Lazy-Train/MegaTrain path, the memory bottleneck is dominated by AdamW optimizer states and CPU/GPU residency decisions, so the first implementation should add an explicit 8-bit optimizer option and scheduler memory accounting for compressed Adam states. FP8 support should remain a later backend layer for selected GPU `Linear` compute experiments, while FSDP multi-GPU + FP8 communication optimization is explicitly pushed behind the current single-GPU optimizer-state work.

**Tech Stack:** Python, PyTorch, bitsandbytes 8-bit/paged optimizers or an equivalent CPU-compatible 8-bit Adam backend, DeepSpeed CPUAdam baseline, TorchAO float8, optional NVIDIA Transformer Engine, HuggingFace model modules, PySCIPOpt, W&B.

## Global Constraints

- Do not commit or push unless the user explicitly asks.
- Use `uv` and the existing `.venv` when running commands.
- Do not start long training jobs from this plan.
- Do not kill or touch other users' processes.
- Preserve the current BF16 + DeepSpeed CPUAdam behavior when 8-bit optimizer and FP8 are disabled.
- Treat FP8 as mixed precision compute/communication, not as FP8 optimizer state compression.
- For the current single-GPU experiments, prioritize 8-bit optimizer memory savings over FP8 training.
- Do not implement FSDP multi-GPU + FP8 training in the current milestone.
- The first FP8 backend, when implemented later, is `torchao`, following LlamaFactory's `fp8_backend: torchao` example.
- `transformer_engine` support is optional and should be behind an explicit backend flag.
- Initial correctness target is Qwen/Llama-style dense decoder SFT; MoE and VLM support come after dense support is stable.

---

## Decision Summary

结论：LlamaFactory 的 `fp8: true` + `optim: paged_adamw_8bit` 组合里，**真正显著省长期训练状态显存/内存的是 8-bit optimizer，而不是 FP8 本身**。

用大白话说：

```text
FP8 主要让部分矩阵乘法、临时 buffer、FSDP all-gather 通信更省。
8-bit optimizer 主要把 Adam 的 m/v 两份动量状态从 FP32 压到 8-bit。
```

所以在 full AdamW 训练的账上：

```text
普通 BF16/FP16 AdamW: 约 16N-18N
8-bit optimizer 后:   约 10N-12N + 少量量化 metadata
主要节省:             Adam m/v 从 8N 降到约 2N，省约 6N
```

对我们当前的 Lazy-Train/MegaTrain 单卡实验来说，FP8 的收益有限，因为单卡没有 FSDP all-gather 这类多卡通信收益，长期占内存的大头仍然是 optimizer states、参数、梯度、CPU/GPU offload 决策。因此本计划的实现优先级应调整为：

1. 先做 8-bit optimizer 支持和调度器显存/内存建模。
2. 再验证 8-bit optimizer 与现有逐层加载、CPU offload、W&B 指标记录是否兼容。
3. FP8 作为后续可选实验项保留；其中 FSDP 多卡 + FP8 训练优先级更靠后，主要用于未来研究 multi-GPU communication buffer 的优化，而不是当前单卡省显存主方案。

## Current Context

MegaTrain currently supports `bfloat16`, `float16`, and `float32` in `infinity/config/yaml_loader.py`. The SFT path loads HuggingFace models on CPU with `torch_dtype=config.dtype`, creates CPU-master layers, and copies layer parameters into GPU templates with the same `config.dtype`. There is no `fp8`, `float8`, `torchao`, `transformer_engine`, `AORecipeKwargs`, or `FP8RecipeKwargs` training path in MegaTrain SFT.

LlamaFactory's FP8 example at `/data2/dataarc/wuxiaojun/RL/LlamaFactory/examples/extras/fp8/llama3_fp8_fsdp_sft.yaml` uses:

```yaml
bf16: true
fp8: true
fp8_backend: torchao
fp8_enable_fsdp_float8_all_gather: true
fsdp:
  - full_shard
  - auto_wrap
```

The implementation is in `/data2/dataarc/wuxiaojun/RL/LlamaFactory/src/llamafactory/train/fp8_utils.py`. It delegates FP8 to HuggingFace Accelerate and external libraries:

```python
from accelerate.utils import AORecipeKwargs
from torchao.float8 import Float8LinearConfig
config = Float8LinearConfig.from_recipe_name("rowwise")
```

For the optional Transformer Engine backend, it uses:

```python
from accelerate.utils import FP8RecipeKwargs
import transformer_engine.pytorch as te
```

LlamaFactory also supports 8-bit optimizer selection through the HuggingFace Trainer optimizer argument. One local example uses:

```yaml
optim: paged_adamw_8bit
```

That means the LlamaFactory FP8 example and the LlamaFactory 8-bit optimizer example solve different parts of the memory problem:

```text
FP8:             mostly compute/temporary/multi-GPU communication memory
8-bit optimizer: long-lived Adam optimizer state memory
```

MegaTrain should borrow the FP8 backend choices and module filtering policy later if we decide to run FP8 smoke experiments, but the immediate single-GPU memory plan should borrow the optimizer-state idea first. FSDP multi-GPU + FP8 should not be implemented in this milestone because MegaTrain is not using `transformers.Trainer` plus `Accelerator.prepare()` for the CPU-master runtime, and current MegaTrain multi-GPU is not an FSDP training stack.

## Important Plain-Language Distinction

FP8 support here means:

```text
Use FP8 for selected Linear/GEMM compute and possibly FP8 communication buffers.
Keep CPU master parameters and AdamW/CPUAdam optimizer states in existing higher precision.
```

It does not mean:

```text
All model parameters, gradients, and Adam optimizer states become FP8.
```

This matters because Lazy-Train's resource optimizer must still model CPUAdam state memory separately from FP8 compute memory.

## Proposed Design

Use a backend abstraction with three levels:

```text
Training config
  -> optimizer state precision config
  -> scheduler memory model for Adam states, params, grads, activations, and PCIe traffic
  -> optional FP8 backend config
  -> optional GPU template conversion
  -> runtime metrics and verification
```

The recommended first milestone is 8-bit optimizer support for the current single-GPU, dense decoder SFT path:

1. Add config parsing for optimizer precision, such as `optimizer.bits: 8` or `optimizer.name: paged_adamw_8bit`.
2. Add a compatibility check that clearly distinguishes DeepSpeed CPUAdam baseline from any 8-bit optimizer backend.
3. Update the PySCIPOpt scheduler memory model so Adam `m/v` states can be modeled as `2N + metadata` instead of `8N`.
4. Log optimizer state precision, estimated state bytes, peak GPU memory, CPU memory, throughput, TFLOPS, train loss, eval loss, and EM to W&B.
5. Run a short BF16 CPUAdam baseline vs 8-bit optimizer smoke test before any full run.

The FP8 work is deferred behind the 8-bit optimizer milestone:

1. Add config parsing for FP8.
2. Add a TorchAO backend helper that converts eligible `torch.nn.Linear` modules.
3. Apply conversion only to GPU-resident templates, not CPU master modules.
4. Log exactly which modules were converted and skipped.
5. Run BF16-vs-FP8 smoke tests on a small model before trying Qwen3.6-27B.

FSDP multi-GPU + FP8 is even later than this single-GPU FP8 smoke work. Transformer Engine support should also be a later FP8 sub-milestone because MegaTrain's manual layer template copies may need TE-specific module replacement rules, and TE may be more sensitive to model architecture and autocast context.

## File Structure

First-priority 8-bit optimizer files:

- Modify `infinity/config/training.py`
  - Add optimizer precision fields, for example `optimizer_name`, `optimizer_state_bits`, and `optimizer_state_metadata_bytes_per_param`.
  - Validate that the default remains the current BF16 + DeepSpeed CPUAdam path.

- Modify `infinity/config/yaml_loader.py`
  - Parse optimizer backend and state-bit settings from YAML.
  - Keep old configs working when the new optimizer fields are absent.

- Modify `infinity/optimizer.py`
  - Add an explicit optimizer factory branch for 8-bit optimizer experiments.
  - Do not silently replace DeepSpeed CPUAdam; the selected backend must be visible in logs and W&B.
  - Treat bitsandbytes `paged_adamw_8bit` as a candidate backend, but verify whether it fits MegaTrain's CPU-master/per-layer GPU template runtime before full training.

- Modify `scripts/solve_lazy_train_schedule.py`
  - Add optimizer-state byte parameters to the PySCIPOpt memory model.
  - Model Adam `m/v` as `8N` for FP32 states and approximately `2N + metadata` for 8-bit states.
  - Keep PCIe transfer constraints separate from optimizer-state compression.

- Modify `examples/sft/train.py`
  - Log optimizer backend, optimizer state bits, estimated optimizer-state bytes, peak GPU memory, CPU memory, throughput, TFLOPS, train loss, eval loss, and EM to W&B.

- Create `tests/test_8bit_optimizer_config.py`
  - Unit tests for YAML parsing and default-preserving behavior.

- Create `tests/test_scheduler_optimizer_memory.py`
  - Unit tests that compare BF16 CPUAdam `8N` Adam states against 8-bit optimizer `2N + metadata` states.

- Create `examples/sft/configs/qwen3_6_27b_metamathqa_b72_gpu2_lazy_8bit_optimizer_smoke.yaml`
  - A disabled-by-default smoke config with `num_steps: 1` or `2`, not a full run config.

Deferred FP8 backlog files:

- Modify `infinity/config/training.py`
  - Add FP8 fields to `CPUMasterConfig`.
  - Validate backend choices and recipe names.

- Modify `infinity/config/yaml_loader.py`
  - Parse a new YAML section named `fp8`.

- Create `infinity/fp8/__init__.py`
  - Export FP8 helper functions.

- Create `infinity/fp8/config.py`
  - Define lightweight dataclasses for FP8 runtime settings and conversion reports.

- Create `infinity/fp8/torchao_backend.py`
  - Implement TorchAO dependency detection and Linear conversion helper.
  - Reuse LlamaFactory's policy: skip embeddings, `lm_head`, output/classifier layers, and dimensions not divisible by 16.

- Modify `infinity/model/cpu_master.py`
  - Apply FP8 conversion to single-GPU layer templates after they are copied to GPU.
  - Leave CPU master layers, CPUAdam states, activation checkpoint policy, and LAZY schedule logic untouched.

- Modify `infinity/model/mp_worker.py`
  - Apply the same FP8 conversion to each worker's GPU layer templates in multi-GPU mode.
  - This is not FSDP multi-GPU + FP8; FSDP support stays out of scope for the current milestone.

- Modify `examples/sft/train.py`
  - Add FP8 metadata to W&B config and step metrics.
  - Log converted/skipped module counts.

- Modify `scripts/solve_lazy_train_schedule.py`
  - Add optional FP8 byte-model arguments for parameter H2D, activation dtype bytes, and compute window assumptions.

- Create `tests/test_fp8_config.py`
  - Unit tests for config parsing and validation.

- Create `tests/test_fp8_torchao_backend.py`
  - Unit tests for module filtering and conversion report behavior.

- Create `examples/sft/configs/qwen3_6_27b_metamathqa_b72_gpu2_lazy_fp8_smoke.yaml`
  - A disabled-by-default smoke config with `num_steps: 1` or `2`, not a full run config.

The FP8 task list below is retained as a backlog from the previous plan version. Do not execute those FP8 tasks before the 8-bit optimizer config, optimizer backend compatibility check, and scheduler memory-accounting tasks are written and reviewed. Do not start FSDP multi-GPU + FP8 implementation from this plan; that needs a separate future design.

## Task 1: Add FP8 Configuration

**Files:**
- Modify: `infinity/config/training.py`
- Modify: `infinity/config/yaml_loader.py`
- Create: `tests/test_fp8_config.py`

**Interfaces:**
- Produces: `CPUMasterConfig.fp8_enabled: bool`
- Produces: `CPUMasterConfig.fp8_backend: str`
- Produces: `CPUMasterConfig.fp8_recipe: str`
- Produces: `CPUMasterConfig.fp8_skip_modules: list[str]`
- Produces: `CPUMasterConfig.fp8_min_dim_multiple: int`

- [ ] **Step 1: Write the failing config test**

Create `tests/test_fp8_config.py`:

```python
"""Tests for FP8 training configuration."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infinity.config.yaml_loader import yaml_to_training_config


def test_fp8_config_is_loaded_from_yaml():
    config = yaml_to_training_config(
        {
            "model": {"name": "dummy"},
            "dataset": {"path": "dummy_train"},
            "fp8": {
                "enabled": True,
                "backend": "torchao",
                "recipe": "rowwise",
                "skip_modules": ["embed", "lm_head"],
                "min_dim_multiple": 16,
            },
        }
    )

    assert config.fp8_enabled is True
    assert config.fp8_backend == "torchao"
    assert config.fp8_recipe == "rowwise"
    assert config.fp8_skip_modules == ["embed", "lm_head"]
    assert config.fp8_min_dim_multiple == 16


def test_fp8_backend_validation_rejects_unknown_backend():
    try:
        yaml_to_training_config(
            {
                "model": {"name": "dummy"},
                "dataset": {"path": "dummy_train"},
                "fp8": {"enabled": True, "backend": "unknown"},
            }
        )
    except ValueError as exc:
        assert "fp8_backend" in str(exc)
    else:
        raise AssertionError("unknown FP8 backend should fail validation")


if __name__ == "__main__":
    test_fp8_config_is_loaded_from_yaml()
    test_fp8_backend_validation_rejects_unknown_backend()
    print("fp8 config tests passed")
```

- [ ] **Step 2: Run the test and verify it fails**

Run:

```bash
uv run python tests/test_fp8_config.py
```

Expected:

```text
AttributeError: 'CPUMasterConfig' object has no attribute 'fp8_enabled'
```

- [ ] **Step 3: Add config fields**

Modify `infinity/config/training.py`:

```python
    # FP8 mixed precision
    fp8_enabled: bool = False
    fp8_backend: str = "torchao"
    fp8_recipe: str = "rowwise"
    fp8_skip_modules: List[str] = field(default_factory=lambda: ["embed", "lm_head", "output", "classifier"])
    fp8_min_dim_multiple: int = 16
```

Add validation in `__post_init__`:

```python
        valid_fp8_backends = ("torchao", "te")
        if self.fp8_backend not in valid_fp8_backends:
            raise ValueError(
                f"fp8_backend must be one of {valid_fp8_backends}, got '{self.fp8_backend}'"
            )
        if self.fp8_min_dim_multiple <= 0:
            raise ValueError(
                f"fp8_min_dim_multiple must be positive, got {self.fp8_min_dim_multiple}"
            )
```

- [ ] **Step 4: Parse YAML fields**

Modify `infinity/config/yaml_loader.py`:

```python
    fp8_cfg = yaml_config.get("fp8", {})
```

Pass these fields into `CPUMasterConfig`:

```python
        fp8_enabled=fp8_cfg.get("enabled", False),
        fp8_backend=fp8_cfg.get("backend", "torchao"),
        fp8_recipe=fp8_cfg.get("recipe", "rowwise"),
        fp8_skip_modules=fp8_cfg.get("skip_modules", ["embed", "lm_head", "output", "classifier"]),
        fp8_min_dim_multiple=fp8_cfg.get("min_dim_multiple", 16),
```

- [ ] **Step 5: Run the test and verify it passes**

Run:

```bash
uv run python tests/test_fp8_config.py
uv run python -m py_compile infinity/config/training.py infinity/config/yaml_loader.py tests/test_fp8_config.py
```

Expected:

```text
fp8 config tests passed
```

## Task 2: Add TorchAO FP8 Backend Helper

**Files:**
- Create: `infinity/fp8/__init__.py`
- Create: `infinity/fp8/config.py`
- Create: `infinity/fp8/torchao_backend.py`
- Create: `tests/test_fp8_torchao_backend.py`

**Interfaces:**
- Consumes: `CPUMasterConfig.fp8_backend`
- Produces: `Fp8ConversionReport`
- Produces: `convert_module_to_fp8(module, config, module_prefix="") -> Fp8ConversionReport`

- [ ] **Step 1: Write the failing backend test**

Create `tests/test_fp8_torchao_backend.py`:

```python
"""Tests for TorchAO FP8 backend selection and filtering."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infinity.config.training import CPUMasterConfig
from infinity.fp8.torchao_backend import should_convert_linear


def test_should_convert_linear_skips_embed_and_lm_head_names():
    config = CPUMasterConfig(
        model_name="dummy",
        dataset_path="dummy_train",
        fp8_enabled=True,
        fp8_skip_modules=["embed", "lm_head", "output", "classifier"],
    )
    linear = torch.nn.Linear(16, 32)

    assert should_convert_linear(linear, "layers.0.mlp.up_proj", config) is True
    assert should_convert_linear(linear, "model.embed_tokens", config) is False
    assert should_convert_linear(linear, "lm_head", config) is False


def test_should_convert_linear_requires_2d_weight_and_dim_multiple():
    config = CPUMasterConfig(
        model_name="dummy",
        dataset_path="dummy_train",
        fp8_enabled=True,
        fp8_min_dim_multiple=16,
    )

    assert should_convert_linear(torch.nn.Linear(16, 32), "ok", config) is True
    assert should_convert_linear(torch.nn.Linear(15, 32), "bad_in", config) is False
    assert should_convert_linear(torch.nn.LayerNorm(16), "norm", config) is False


if __name__ == "__main__":
    test_should_convert_linear_skips_embed_and_lm_head_names()
    test_should_convert_linear_requires_2d_weight_and_dim_multiple()
    print("fp8 torchao backend tests passed")
```

- [ ] **Step 2: Run the test and verify it fails**

Run:

```bash
uv run python tests/test_fp8_torchao_backend.py
```

Expected:

```text
ModuleNotFoundError: No module named 'infinity.fp8'
```

- [ ] **Step 3: Add conversion report dataclass**

Create `infinity/fp8/config.py`:

```python
from dataclasses import dataclass, field


@dataclass
class Fp8ConversionReport:
    """Summary of FP8 module conversion decisions."""

    backend: str
    converted_modules: list[str] = field(default_factory=list)
    skipped_modules: list[str] = field(default_factory=list)
    unavailable_reason: str = ""

    @property
    def converted_count(self) -> int:
        return len(self.converted_modules)

    @property
    def skipped_count(self) -> int:
        return len(self.skipped_modules)
```

- [ ] **Step 4: Add TorchAO backend filter**

Create `infinity/fp8/torchao_backend.py`:

```python
import logging

import torch

from infinity.config.training import CPUMasterConfig
from infinity.fp8.config import Fp8ConversionReport


logger = logging.getLogger(__name__)


def should_convert_linear(module: torch.nn.Module, module_name: str, config: CPUMasterConfig) -> bool:
    lowered_name = module_name.lower()
    if any(skip_name.lower() in lowered_name for skip_name in config.fp8_skip_modules):
        return False
    if not isinstance(module, torch.nn.Linear):
        return False
    if not hasattr(module, "weight") or len(module.weight.shape) != 2:
        return False

    out_features, in_features = module.weight.shape
    multiple = config.fp8_min_dim_multiple
    return in_features % multiple == 0 and out_features % multiple == 0


def convert_module_to_fp8(
    module: torch.nn.Module,
    config: CPUMasterConfig,
    module_prefix: str = "",
) -> Fp8ConversionReport:
    report = Fp8ConversionReport(backend=config.fp8_backend)
    if not config.fp8_enabled:
        return report

    if config.fp8_backend != "torchao":
        report.unavailable_reason = f"backend {config.fp8_backend} is not handled by torchao_backend"
        return report

    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ImportError as exc:
        report.unavailable_reason = f"torchao is not installed: {exc}"
        logger.warning("FP8 requested but TorchAO is unavailable: %s", exc)
        return report

    float8_config = Float8LinearConfig.from_recipe_name(config.fp8_recipe)

    def module_filter(child_module: torch.nn.Module, child_name: str) -> bool:
        full_name = f"{module_prefix}.{child_name}" if module_prefix else child_name
        decision = should_convert_linear(child_module, full_name, config)
        if decision:
            report.converted_modules.append(full_name)
        elif isinstance(child_module, torch.nn.Linear):
            report.skipped_modules.append(full_name)
        return decision

    convert_to_float8_training(
        module,
        config=float8_config,
        module_filter_fn=module_filter,
    )
    return report
```

- [ ] **Step 5: Export helpers**

Create `infinity/fp8/__init__.py`:

```python
from infinity.fp8.config import Fp8ConversionReport
from infinity.fp8.torchao_backend import convert_module_to_fp8, should_convert_linear


__all__ = ["Fp8ConversionReport", "convert_module_to_fp8", "should_convert_linear"]
```

- [ ] **Step 6: Run tests**

Run:

```bash
uv run python tests/test_fp8_torchao_backend.py
uv run python -m py_compile infinity/fp8/__init__.py infinity/fp8/config.py infinity/fp8/torchao_backend.py
```

Expected:

```text
fp8 torchao backend tests passed
```

## Task 3: Integrate FP8 Conversion into Single-GPU CPU Master

**Files:**
- Modify: `infinity/model/cpu_master.py`
- Test: `tests/test_fp8_torchao_backend.py`

**Interfaces:**
- Consumes: `convert_module_to_fp8(module, config, module_prefix)`
- Produces: `CPUMasterModel.fp8_reports: list[Fp8ConversionReport]`

- [ ] **Step 1: Add a test for reporting helper**

Extend `tests/test_fp8_torchao_backend.py` with a pure reporting test that does not require TorchAO:

```python
from infinity.fp8.config import Fp8ConversionReport


def test_fp8_conversion_report_counts_modules():
    report = Fp8ConversionReport(
        backend="torchao",
        converted_modules=["layers.0.mlp.up_proj"],
        skipped_modules=["lm_head"],
    )

    assert report.converted_count == 1
    assert report.skipped_count == 1
```

Add it to the `__main__` block.

- [ ] **Step 2: Run the test**

Run:

```bash
uv run python tests/test_fp8_torchao_backend.py
```

Expected:

```text
fp8 torchao backend tests passed
```

- [ ] **Step 3: Add FP8 conversion method**

Modify `infinity/model/cpu_master.py`:

```python
    def _maybe_convert_gpu_template_to_fp8(self, module, module_prefix):
        if not getattr(self.config, "fp8_enabled", False):
            return None
        if self.config.fp8_backend != "torchao":
            logger.warning("FP8 backend %s is not implemented in CPU master yet", self.config.fp8_backend)
            return None

        from infinity.fp8 import convert_module_to_fp8

        report = convert_module_to_fp8(module, self.config, module_prefix=module_prefix)
        if report.unavailable_reason:
            logger.warning("FP8 conversion unavailable for %s: %s", module_prefix, report.unavailable_reason)
        else:
            logger.info(
                "FP8 converted %s: converted=%d skipped=%d",
                module_prefix,
                report.converted_count,
                report.skipped_count,
            )
        self.fp8_reports.append(report)
        return report
```

Initialize the report list in `__init__` before GPU contexts are created:

```python
        self.fp8_reports = []
```

- [ ] **Step 4: Apply conversion after GPU layer template creation**

In `_create_gpu_context`, after each template is moved to GPU and parameters are frozen, call:

```python
                    self._maybe_convert_gpu_template_to_fp8(
                        template,
                        module_prefix=f"layers.group_{gid}.buffer_{len(templates)}",
                    )
```

Keep this call after:

```python
                    template = template.to(device)
                    for p in template.parameters():
                        p.requires_grad_(False)
```

- [ ] **Step 5: Verify compile**

Run:

```bash
uv run python -m py_compile infinity/model/cpu_master.py infinity/fp8/torchao_backend.py
```

Expected: exit code `0`.

## Task 4: Integrate FP8 Conversion into Multi-GPU Workers

**Files:**
- Modify: `infinity/model/mp_worker.py`
- Test: `tests/test_fp8_torchao_backend.py`

**Interfaces:**
- Consumes: `convert_module_to_fp8`
- Produces: per-worker logging for converted/skipped modules

- [ ] **Step 1: Add worker-local helper**

Modify `infinity/model/mp_worker.py`:

```python
def _maybe_convert_worker_template_to_fp8(template, shared_state, module_prefix):
    config = shared_state.config
    if not getattr(config, "fp8_enabled", False):
        return None
    if config.fp8_backend != "torchao":
        logger.warning("Worker FP8 backend %s is not implemented yet", config.fp8_backend)
        return None

    from infinity.fp8 import convert_module_to_fp8

    report = convert_module_to_fp8(template, config, module_prefix=module_prefix)
    if report.unavailable_reason:
        logger.warning("Worker FP8 conversion unavailable for %s: %s", module_prefix, report.unavailable_reason)
    else:
        logger.info(
            "Worker FP8 converted %s: converted=%d skipped=%d",
            module_prefix,
            report.converted_count,
            report.skipped_count,
        )
    return report
```

- [ ] **Step 2: Apply it where worker templates are created**

In `_create_worker_gpu_context`, after each representative layer template is moved to GPU and parameters are frozen, call:

```python
                _maybe_convert_worker_template_to_fp8(
                    template,
                    shared_state,
                    module_prefix=f"rank_{rank}.layers.group_{gid}.buffer_{len(templates)}",
                )
```

- [ ] **Step 3: Verify compile**

Run:

```bash
uv run python -m py_compile infinity/model/mp_worker.py
```

Expected: exit code `0`.

## Task 5: Add FP8 Metrics and W&B Logging

**Files:**
- Modify: `examples/sft/train.py`

**Interfaces:**
- Consumes: `model.fp8_reports`
- Produces W&B config fields:
  - `fp8_enabled`
  - `fp8_backend`
  - `fp8_recipe`
  - `fp8_converted_modules`
  - `fp8_skipped_modules`

- [ ] **Step 1: Add config metadata**

In `init_wandb`, add:

```python
        "fp8_enabled": config.fp8_enabled,
        "fp8_backend": config.fp8_backend,
        "fp8_recipe": config.fp8_recipe,
        "fp8_min_dim_multiple": config.fp8_min_dim_multiple,
```

- [ ] **Step 2: Add train metric fields**

Near existing LAZY metric extraction in the training loop:

```python
            fp8_reports = getattr(model, "fp8_reports", [])
            fp8_converted_count = sum(report.converted_count for report in fp8_reports)
            fp8_skipped_count = sum(report.skipped_count for report in fp8_reports)
```

Add to JSON metrics:

```python
                "fp8_enabled": config.fp8_enabled,
                "fp8_backend": config.fp8_backend,
                "fp8_recipe": config.fp8_recipe,
                "fp8_converted_modules": fp8_converted_count,
                "fp8_skipped_modules": fp8_skipped_count,
```

Add to W&B metrics:

```python
                    "fp8/enabled": int(config.fp8_enabled),
                    "fp8/converted_modules": fp8_converted_count,
                    "fp8/skipped_modules": fp8_skipped_count,
```

- [ ] **Step 3: Verify compile**

Run:

```bash
uv run python -m py_compile examples/sft/train.py
```

Expected: exit code `0`.

## Task 6: Update Lazy-Train Scheduler Byte Model

**Files:**
- Modify: `scripts/solve_lazy_train_schedule.py`
- Modify: `docs/superpowers/specs/2026-07-08-lazy-train-modeling-results.zh.md`
- Test: `tests/test_lazy_schedule_peak_cap.py`

**Interfaces:**
- Consumes existing schedule solver fields:
  - `dtype_bytes`
  - `estimated_layer_param_bytes`
  - `mandatory_h2d_window_bytes`
  - `mandatory_d2h_window_bytes`
- Produces new metadata:
  - `compute_dtype`
  - `activation_dtype_bytes`
  - `param_transfer_dtype_bytes`
  - `fp8_compute_enabled`

- [ ] **Step 1: Add solver CLI arguments**

Modify `scripts/solve_lazy_train_schedule.py`:

```python
    parser.add_argument("--compute-dtype", default="bfloat16", choices=["bfloat16", "float16", "float32", "fp8"])
    parser.add_argument("--activation-dtype-bytes", type=float, default=0.0)
    parser.add_argument("--param-transfer-dtype-bytes", type=float, default=0.0)
    parser.add_argument("--fp8-compute-enabled", action="store_true")
```

- [ ] **Step 2: Resolve effective byte sizes**

Add helper:

```python
def resolve_dtype_bytes(default_dtype_bytes: int, override_bytes: float) -> float:
    return float(override_bytes) if override_bytes and override_bytes > 0 else float(default_dtype_bytes)
```

Use:

```python
    activation_dtype_bytes = resolve_dtype_bytes(args.dtype_bytes, args.activation_dtype_bytes)
    param_transfer_dtype_bytes = resolve_dtype_bytes(args.dtype_bytes, args.param_transfer_dtype_bytes)
```

Then compute activation bytes with `activation_dtype_bytes`:

```python
    activation_bytes = int(args.batch_size * args.max_seq_len * hidden_size * activation_dtype_bytes)
```

And layer parameter transfer bytes with `param_transfer_dtype_bytes`:

```python
    estimated_layer_param_bytes = estimate_transformer_layer_param_bytes(
        text_config, param_transfer_dtype_bytes
    )
```

Adjust `estimate_transformer_layer_param_bytes` to accept `float` and return `int`.

- [ ] **Step 3: Write metadata**

Add:

```python
        "compute_dtype": args.compute_dtype,
        "activation_dtype_bytes": activation_dtype_bytes,
        "param_transfer_dtype_bytes": param_transfer_dtype_bytes,
        "fp8_compute_enabled": args.fp8_compute_enabled,
```

- [ ] **Step 4: Add a byte override test**

Add to `tests/test_lazy_schedule_peak_cap.py`:

```python
from scripts.solve_lazy_train_schedule import resolve_dtype_bytes


def test_dtype_byte_override_uses_override_when_positive():
    assert resolve_dtype_bytes(2, 1.0) == 1.0
    assert resolve_dtype_bytes(2, 0.0) == 2.0
```

- [ ] **Step 5: Run tests**

Run:

```bash
uv run python tests/test_lazy_schedule_peak_cap.py
uv run python -m py_compile scripts/solve_lazy_train_schedule.py
```

Expected: tests pass and compile exits `0`.

## Task 7: Add FP8 Smoke Config

**Files:**
- Create: `examples/sft/configs/qwen3_6_27b_metamathqa_b72_gpu2_lazy_fp8_smoke.yaml`

**Interfaces:**
- Consumes `fp8` YAML section from Task 1.
- Produces a one-step or two-step smoke config only.

- [ ] **Step 1: Create smoke config**

Create `examples/sft/configs/qwen3_6_27b_metamathqa_b72_gpu2_lazy_fp8_smoke.yaml`:

```yaml
# Qwen3.6 27B LAZY-Train FP8 smoke config.
# This is for functionality testing only. It is not a paper-comparable run.

model:
  name: "/data1/dataarc/models/Qwen3.6-27B"
  dtype: "bfloat16"
  device: 0
  attn_implementation: "sdpa"
  trust_remote_code: true

dataset:
  path: "/data2/dataarc/wuxiaojun/RL/MegaTrain/data/metamathqa_modelscope_70_30/train"
  max_seq_len: 1024
  num_workers: 0
  query_field: "query"
  response_field: "response"
  template: "qwen3_5_nothink"
  enable_thinking: false
  train_on_prompt: false

eval:
  path: "/data2/dataarc/wuxiaojun/RL/MegaTrain/data/metamathqa_modelscope_70_30/test"
  initial: true
  initial_sample_fraction: 0.01
  batch_size: 8
  num_workers: 0
  sample_size: 128
  seed: 42
  max_batches: 2

training:
  batch_size: 8
  gradient_accumulation_steps: 1
  num_steps: 2
  learning_rate: 1.0e-5
  weight_decay: 0.01
  max_grad_norm: 1.0
  skip_nonfinite_grad: true
  nonfinite_grad_abort_after: 1
  seed: 42

optimizer:
  type: "deepspeed_adam"
  beta1: 0.9
  beta2: 0.999
  eps: 1.0e-8

memory:
  checkpoint_interval: 4
  num_grad_slabs: 12

fp8:
  enabled: true
  backend: "torchao"
  recipe: "rowwise"
  skip_modules:
    - "embed"
    - "lm_head"
    - "output"
    - "classifier"
  min_dim_multiple: 16

logging:
  log_interval: 1
  enable_timing: true
  metrics_jsonl: "/data2/dataarc/wuxiaojun/RL/MegaTrain/metrics/qwen3_6_27b_fp8_smoke_metrics.jsonl"

wandb:
  enabled: true
  project: "LazyTrain"
  name: "qwen3.6-27b-metamathqa-lazy-fp8-smoke"
  tags:
    - "fp8"
    - "torchao"
    - "lazy-train"
    - "smoke"
```

- [ ] **Step 2: Verify config loads**

Run:

```bash
uv run python - <<'PY'
from infinity.config.yaml_loader import load_training_config
cfg = load_training_config("examples/sft/configs/qwen3_6_27b_metamathqa_b72_gpu2_lazy_fp8_smoke.yaml")
print(cfg.fp8_enabled, cfg.fp8_backend, cfg.fp8_recipe, cfg.batch_size, cfg.num_steps)
PY
```

Expected:

```text
True torchao rowwise 8 2
```

## Task 8: Environment Check Script

**Files:**
- Create: `scripts/check_fp8_support.py`

**Interfaces:**
- Produces a quick report for FP8 backend availability.

- [ ] **Step 1: Add the script**

Create `scripts/check_fp8_support.py`:

```python
#!/usr/bin/env python
"""Check optional FP8 training dependencies."""

import importlib.util
import json

import torch


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main():
    report = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "torchao_available": has_module("torchao"),
        "transformer_engine_available": has_module("transformer_engine"),
        "float8_dtypes": [
            name for name in ("float8_e4m3fn", "float8_e5m2")
            if hasattr(torch, name)
        ],
    }
    if torch.cuda.is_available():
        report["device_name_0"] = torch.cuda.get_device_name(0)
        report["device_capability_0"] = torch.cuda.get_device_capability(0)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it**

Run:

```bash
uv run python scripts/check_fp8_support.py
```

Expected:

```text
JSON report showing torchao_available and transformer_engine_available
```

## Task 9: Verification Matrix

**Files:**
- Modify: `docs/superpowers/specs/2026-07-08-lazy-train-modeling-results.zh.md`
- Create: `docs/superpowers/specs/2026-07-08-lazy-train-fp8-verification.zh.md`

**Interfaces:**
- Produces a documented pass/fail checklist before any full run.

- [ ] **Step 1: Create verification doc**

Create `docs/superpowers/specs/2026-07-08-lazy-train-fp8-verification.zh.md` with this content:

```markdown
# LAZY-Train FP8 Verification Checklist

日期：2026-07-08

## 必须先过的检查

1. `uv run python scripts/check_fp8_support.py` 显示 `torchao_available=true`。
2. `uv run python tests/test_fp8_config.py` 通过。
3. `uv run python tests/test_fp8_torchao_backend.py` 通过。
4. FP8 smoke config 可以被 `load_training_config` 读取。
5. 单步 smoke run 记录 `fp8/enabled=1`、`fp8/converted_modules>0`。
6. 初始 eval loss 是有限值。
7. 第 1 步和第 2 步 train loss 是有限值。

## 不把这些当成 FP8 成功

- 只设置 `dtype: bfloat16`。
- 只在 rollout 里设置 `quantization=fp8`。
- W&B 里只有 `fp8/enabled=1`，但 `fp8/converted_modules=0`。
- 训练没有报错但 loss 是 NaN 或 Inf。

## 首轮对比指标

| 指标 | BF16 baseline | FP8 smoke |
| --- | ---: | ---: |
| initial eval loss | 待记录 | 待记录 |
| train loss step 1 | 待记录 | 待记录 |
| train loss step 2 | 待记录 | 待记录 |
| tokens/s | 待记录 | 待记录 |
| TFLOPS | 待记录 | 待记录 |
| GPU peak GB | 待记录 | 待记录 |
| converted Linear modules | 不适用 | 待记录 |
```

- [ ] **Step 2: Self-check the doc**

Run:

```bash
rg -n "待记录|fp8/enabled|converted_modules|NaN|Inf" docs/superpowers/specs/2026-07-08-lazy-train-fp8-verification.zh.md
```

Expected: entries appear intentionally as measurement slots and failure criteria.

## Task 10: Optional Transformer Engine Backend

**Files:**
- Modify: `infinity/fp8/torchao_backend.py`
- Create: `infinity/fp8/te_backend.py`
- Test: `tests/test_fp8_te_backend.py`

**Interfaces:**
- Consumes: `CPUMasterConfig.fp8_backend == "te"`
- Produces: explicit error when `transformer_engine` is missing.

- [ ] **Step 1: Add missing-dependency test**

Create `tests/test_fp8_te_backend.py`:

```python
"""Tests for optional Transformer Engine backend dependency handling."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infinity.config.training import CPUMasterConfig
from infinity.fp8.te_backend import check_te_available


def test_te_backend_check_returns_boolean_and_reason():
    config = CPUMasterConfig(
        model_name="dummy",
        dataset_path="dummy_train",
        fp8_enabled=True,
        fp8_backend="te",
    )
    available, reason = check_te_available(config)
    assert isinstance(available, bool)
    assert isinstance(reason, str)


if __name__ == "__main__":
    test_te_backend_check_returns_boolean_and_reason()
    print("fp8 te backend tests passed")
```

- [ ] **Step 2: Add TE backend skeleton**

Create `infinity/fp8/te_backend.py`:

```python
from infinity.config.training import CPUMasterConfig


def check_te_available(config: CPUMasterConfig) -> tuple[bool, str]:
    try:
        import transformer_engine.pytorch  # noqa: F401
    except ImportError as exc:
        return False, f"transformer_engine is not installed: {exc}"
    return True, f"transformer_engine backend requested with recipe={config.fp8_recipe}"
```

- [ ] **Step 3: Run tests**

Run:

```bash
uv run python tests/test_fp8_te_backend.py
uv run python -m py_compile infinity/fp8/te_backend.py
```

Expected:

```text
fp8 te backend tests passed
```

## Open Engineering Questions

0. 8-bit optimizer backend: verify whether bitsandbytes `paged_adamw_8bit` can operate correctly with MegaTrain's CPU-master/per-layer GPU template runtime. If not, use a CPU-compatible 8-bit Adam implementation or keep DeepSpeed CPUAdam as the baseline and only model 8-bit as a future backend.
1. TorchAO API version: the exact conversion function name may differ by installed TorchAO version. The environment check must report version and the implementation must fail loudly if the expected API is missing.
2. CPU-master parameter copies: FP8 conversion should not mutate CPU master modules or CPUAdam parameters.
3. Gradient dtype: confirm whether gradients produced by converted FP8 Linear modules return in BF16/FP32-compatible dtype for the existing CPU gradient accumulation path.
4. Activation checkpoint dtype: decide whether saved activations remain BF16 initially. The safe first version should keep activation checkpoints in `config.dtype`.
5. Scheduler byte model: initial solver should model FP8 compute as optional byte overrides, not assume all H2D/D2H traffic halves automatically.
6. Multi-GPU: current MegaTrain multi-GPU is data parallel workers, not FSDP. LlamaFactory's `fp8_enable_fsdp_float8_all_gather` does not directly map to current MegaTrain.
7. MoE: do not claim DeepSeek-V4-style MoE support until expert module filtering and router stability are tested.

## Success Criteria

The first milestone is complete when:

```text
8-bit optimizer disabled:
  Existing BF16 + DeepSpeed CPUAdam configs behave exactly as before.

8-bit optimizer enabled in smoke mode:
  Config loads.
  Backend compatibility is checked and logged.
  Adam m/v memory is estimated as approximately 2N + metadata instead of 8N.
  PySCIPOpt scheduler output includes the compressed optimizer-state memory.
  Initial eval loss is finite.
  Two-step smoke training loss is finite.
  W&B logs optimizer backend, optimizer state bits, peak GPU memory, CPU memory, throughput, TFLOPS, train loss, eval loss, and EM fields.
```

The FP8 backlog milestone is complete when:

```text
FP8 enabled with torchao:
  Config loads.
  TorchAO availability is checked.
  Eligible GPU Linear templates are converted.
  Embedding and lm_head are skipped.
  W&B logs fp8/enabled=1 and fp8/converted_modules>0.
Lazy scheduler accepts FP8 byte overrides.
Peak memory and PCIe traffic estimates are regenerated for Qwen3.6-27B.
BF16 vs FP8 smoke results are documented side by side.
```

## Execution Notes

- Run all commands from `/data2/dataarc/wuxiaojun/RL/MegaTrain`.
- Use `uv run ...`.
- Do not launch full Qwen3.6-27B training until the 8-bit optimizer smoke config passes.
- Do not use `git commit` in the implementation unless the user explicitly asks.
- Keep W&B project as `LazyTrain` for experiments.

## Self-Review

- Spec coverage: The plan now states the 8-bit optimizer first conclusion, separates optimizer-state memory savings from FP8 compute/communication savings, and keeps the FP8 implementation tasks as a second-priority backlog.
- Placeholder scan: The plan contains no implementation placeholders. Measurement tables intentionally use `待记录` in a verification document to mark experiment outputs that must be filled by actual runs.
- Type consistency: The planned config names are consistent across `CPUMasterConfig`, YAML loader, backend helper, and W&B logging.
