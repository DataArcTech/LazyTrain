# LAZY-Train 8-bit Optimizer State Results

Date: 2026-07-09

## Summary

This document records the first LAZY-Train integration of LlamaFactory-style
8-bit optimizer config names and the matching PySCIPOpt schedule.

Chinese modeling note for the alpha+ scheduler:
`docs/superpowers/specs/2026-07-10-lazy-train-alpha-plus-pyscipopt-modeling.zh.md`

The important conclusion is:

- `paged_adamw_8bit`, `adamw_8bit`, and `bnb_adamw_8bit` are accepted in YAML.
- LazyTrain maps those names to `cpu_adamw_8bit`, because LazyTrain keeps
  trainable parameters and optimizer steps in CPU master memory.
- The new optimizer reduces modeled AdamW moment-state memory from FP32 Adam
  style storage to blockwise 8-bit storage.
- Full CPU 8-bit AdamW is correct enough for smoke tests and memory studies, but
  much slower than DeepSpeed CPUAdam for full Qwen3.6-27B training.
- The current alpha+ path is `hybrid_adamw_8bit`: keep DeepSpeed CPUAdam as the
  fast path, place only a small optimizer-state slice in 8-bit, and enable fast
  foreach-based grad clipping.

Plain language: full 8-bit is not the fast path. A conservative hybrid version
can beat alpha because fast grad clipping saves more time than the small 8-bit
slice costs.

## Implementation

Runtime optimizer:

- `infinity/optimizer_8bit.py`
- `CPUAdamW8bit`
- fused C++ CPU kernel: `infinity/csrc/adamw_8bit_cpu.cpp`
- blockwise quantized first moment: int8 + FP32 scale per block
- blockwise quantized second moment: uint8 + FP32 scale per block
- default block size: `4096`

Config aliases:

- `adamw_8bit` -> `cpu_adamw_8bit`
- `paged_adamw_8bit` -> `cpu_adamw_8bit`
- `bnb_adamw_8bit` -> `cpu_adamw_8bit`
- `hybrid_adamw_8bit` -> hybrid DeepSpeed CPUAdam + LazyTrain CPU AdamW 8-bit

Why not directly use LlamaFactory's bitsandbytes path:

- LlamaFactory's `paged_adamw_8bit` is designed around the Transformers Trainer
  optimizer path and bitsandbytes CUDA/GPU optimizer states.
- LazyTrain's current single-GPU architecture streams layers through GPU memory
  and keeps master trainable parameters plus optimizer steps on CPU.
- Therefore the first compatible implementation is CPU-native, not a direct
  bitsandbytes optimizer drop-in.

Fused backend behavior:

- The optimizer tries to JIT-build a fused C++ CPU extension when `fused` is not
  set to `False`.
- `MEGATRAIN_DISABLE_FUSED_ADAMW8BIT=1` disables the extension.
- If the extension build fails in auto mode, LazyTrain falls back to the Python
  reference implementation.
- If `fused=True` is passed explicitly, build failure is treated as an error.
- `ninja` is required by `torch.utils.cpp_extension.load`.

Plain language: the C++ path is now the preferred 8-bit optimizer backend, but
the old Python path remains as a correctness fallback.

## PySCIPOpt Model Update

The schedule solver now accepts optimizer-state memory mode:

```bash
--optimizer-state-mode fp32_adam
--optimizer-state-mode 8bit_adam
--optimizer-state-mode hybrid_8bit_adam
--optimizer-block-size 4096
--optimizer-max-8bit-fraction 0.02
--optimizer-alpha-step-sec 119.18
--optimizer-fast-grad-clip-saving-sec 18
--optimizer-full-8bit-extra-step-sec 123
--cpu-memory-budget-gb 256
--cpu-extra-overhead-gb 32
```

The CPU activation budget can be derived as:

```text
CPU activation budget
  = CPU memory budget
  - CPU parameter bytes
  - CPU gradient bytes
  - CPU optimizer-state bytes
  - extra CPU overhead bytes
```

Plain language: after reserving CPU RAM for model weights, gradients, optimizer
states, and runtime overhead, the remaining CPU memory can be used for activation
offload.

For `hybrid_8bit_adam`, PySCIPOpt also chooses the largest 8-bit parameter
fraction allowed by a step-time budget:

```text
estimated hybrid step time
  = alpha step time
  - fast grad-clip saving
  + full 8-bit extra step cost * selected 8-bit fraction
```

Plain language: the solver spends only the time saved by faster grad clipping.
If CPU 8-bit Adam becomes faster later, this constraint will automatically allow
a larger 8-bit slice.

## Solved Schedule

Schedule file:

```bash
schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_pcie_pool.json
```

Key metadata:

| Item | Value |
|:-----|:------|
| Model | `/data1/dataarc/models/Qwen3.6-27B` |
| Batch size | `72` |
| Max sequence length | `1024` |
| GPU peak cap | `70GB` |
| Optimizer state mode | `8bit_adam` |
| Estimated model params | `23.68B` |
| Estimated optimizer state | `44.16GB` |
| CPU memory budget | `256GB` |
| Extra CPU overhead | `32GB` |
| Derived CPU activation budget | `91.62GB` |
| Checkpoints | `52` |
| GPU checkpoints | `30` |
| CPU offload checkpoints | `22` |
| SCIP status | `timelimit` |
| Exposed activation communication | `0.0ms` |

Plain language: compared with FP32 Adam moments, the solver sees much more CPU
headroom. It uses that headroom to place 22 activation checkpoints on CPU while
keeping the modeled GPU peak under 70GB.

## Hybrid Alpha+ Schedule

Schedule file:

```bash
schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_pcie_pool.json
```

Key metadata:

| Item | Value |
|:-----|:------|
| Optimizer state mode | `hybrid_8bit_adam` |
| Max 8-bit fraction | `0.02` |
| Selected modeled 8-bit fraction | `0.02` |
| Estimated optimizer state | `173.80GB` |
| Estimated hybrid step | `103.64s` |
| Checkpoints | `52` |
| GPU checkpoints | `30` |
| CPU offload checkpoints | `22` |
| Modeled GPU peak cap | `70GB` |

The first attempted hybrid fraction, `0.1463`, was rejected by experiment:
it exceeded the alpha step-time budget and transient CPU RSS rose above alpha.
The conservative `0.02` cap is the current runnable alpha+ choice.

Plain language: 14.6% 8-bit was too much for the current CPU kernel. 2% is small,
but it keeps the same LAZY activation schedule and leaves enough time budget to
beat alpha.

## GPU Smoke Result

Smoke config:

```bash
examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_smoke.yaml
```

Smoke command shape:

```bash
GPU_ID=2 \
CONFIG=examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_smoke.yaml \
NUM_STEPS=1 \
./scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_tmux.sh
```

Observed result from the completed smoke run:

| Metric | Value |
|:-------|:------|
| Initial eval loss | `2.1464` |
| Initial eval time | `8.65s` |
| Train loss, step 1 | `1.7794` |
| Step time | `423.34s` |
| Forward time | `14.21s` |
| Backward time | `26.85s` |
| Tokens/s | `174.2` |
| TFLOPS | `28.2` |
| Torch GPU peak allocated | `68.84GB` |
| Torch GPU reserved | `73.86GB` |
| CPU RSS | `214.22GB` |

Plain language: the schedule fits under the intended 70GB allocated-memory cap,
but the current CPU 8-bit optimizer is too slow. The expensive part is not the
forward/backward kernel path; it is the CPU-side optimizer update and state
quantization/dequantization work.

## Fused C++ Kernel Update

After the initial smoke result, a fused C++ CPU kernel was added for the 8-bit
optimizer step. The kernel updates parameters and blockwise quantized Adam
states in one C++ call per parameter tensor, avoiding full FP32 moment tensors in
Python.

Local CPU microbenchmark, `20,000,000` bf16 parameters, block size `4096`:

| Backend | Step 1 | Step 2 |
|:--------|:-------|:-------|
| Python fallback | `0.1188s` | `0.1720s` |
| Fused C++ CPU | `0.0917s` | `0.0941s` |

The fused backend is therefore faster in the synthetic optimizer-only benchmark.
However, a 2-step Qwen3.6-27B GPU smoke was stopped before step 1 completed
because GPU utilization was `0%`, GPU memory was held at about `77GB`, and the
process was still in the CPU optimizer/sync stage. That means the fused kernel is
an improvement, but not yet enough to make full 27B batch-72 8-bit optimizer
training a safe default run.

Plain language: we removed a lot of Python overhead, but a true DeepSpeed-class
8-bit CPU optimizer still needs more work, especially multi-tensor batching,
better SIMD/vectorization, and reducing post-optimizer CPU-to-GPU sync cost.

## Hybrid Alpha+ Smoke Result

Smoke config:

```bash
examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_smoke.yaml
```

Smoke command shape:

```bash
GPU_ID=2 \
CONFIG=examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_smoke.yaml \
NUM_STEPS=1 \
./scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_tmux.sh
```

Observed partition:

| Item | Value |
|:-----|:------|
| Configured 8-bit fraction | `0.02` |
| Actual 8-bit tensors | `1` |
| Actual 8-bit params | `1.27B` |
| Actual fast-path params | `25.67B` |
| 8-bit fused backend | available |

Observed one-step result:

| Run | Step time | TFLOPS | Tokens/s | CPU RSS | GPU peak |
|:----|----------:|-------:|---------:|--------:|---------:|
| LAZY alpha, DeepSpeed CPUAdam | `119.18s` | `100.0` | `618.6` | `361.41GB` | `68.84GB` |
| Full CPU AdamW 8-bit | `423.34s` | `28.2` | `174.2` | `214.22GB` | `68.84GB` |
| Hybrid 2% 8-bit + fast clip | `98.70s` | `120.7` | `747.0` | `354.33GB` | `68.84GB` |

Hybrid phase breakdown:

| Phase | Time |
|:------|-----:|
| Forward | `12.97s` |
| Backward | `27.13s` |
| Grad clip | `15.46s` |
| Optimizer step | `38.80s` |
| Param sync | `1.26s` |
| Zero grad | `3.08s` |

Plain language: the hybrid smoke is better than alpha on this one-step test:
about `17%` lower latency, `21%` higher TFLOPS, and about `7GB` lower CPU RSS.
The memory saving is modest because the 8-bit slice is deliberately small.

## Recommended Use

Use DeepSpeed CPUAdam for the main alpha comparison:

```bash
scripts/run_qwen3_6_27b_metamathqa_b72_baseline_tmux.sh
scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_tmux.sh
```

Use CPU AdamW 8-bit only for controlled experiments:

```bash
scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_tmux.sh
```

The 8-bit runner refuses multi-step runs unless explicitly enabled:

```bash
ALLOW_SLOW_8BIT_FULL=1
```

Plain language: if a full 8-bit run is launched, it is a conscious memory study,
not the fair throughput baseline.

Use the current alpha+ hybrid path when the goal is to beat LAZY alpha while
still exercising the 8-bit optimizer code path:

```bash
scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_tmux.sh
```

This is the third published experiment version after baseline and alpha:

| Version | Optimizer switch | Grad clipping switch | Purpose |
|:--------|:-----------------|:---------------------|:--------|
| Baseline | `optimizer.type: deepspeed_adam` | `optimizer.fast_grad_clip: false` by default | MegaTrain-compatible comparison |
| Alpha | `optimizer.type: deepspeed_adam` | `optimizer.fast_grad_clip: false` by default | LAZY peak70 scheduling comparison |
| Alpha+ hybrid8bit-fastclip | `optimizer.type: hybrid_adamw_8bit`, `optimizer.eight_bit_fraction: 0.02` | `optimizer.fast_grad_clip: true` | Keep CPUAdam speed while testing a small 8-bit optimizer-state slice |

Plain language: alpha+ is not the full 8-bit optimizer. It is a switchable
combination of a small 8-bit state partition and a faster CPU gradient clipping
path. Turning it off means setting `optimizer.type` back to `deepspeed_adam`;
turning only fast clipping off means setting `optimizer.fast_grad_clip: false`.

## Next Optimization Direction

The current implementation proves the interface, schedule model, and first fused
C++ backend. To make 8-bit optimizer state practical for full runs, the optimizer
step needs a faster backend:

- A stronger C++/SIMD CPU implementation similar in spirit to DeepSpeed CPUAdam,
  preferably with multi-tensor batching.
- Or a real bitsandbytes/paged optimizer path after changing the runtime to keep
  compatible optimizer-owned CUDA state.
- Or a hybrid strategy that keeps DeepSpeed CPUAdam as the fast path and uses
  optimizer-state quantization only when CPU RAM is the binding resource.
