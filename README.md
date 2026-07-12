<div align="center">

# LAZY-Train

### Limited-resource Allocation toward Zero-waste Yield Optimization in Large Language Model Training


[![Alpha](https://img.shields.io/badge/status-alpha-orange)](#lazy-train-alpha-qwen36-27b--metamathqa)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)

**LAZY-Train turns memory-limited single-GPU LLM training into an explicit resource allocation problem. It schedules layer checkpoints, CPU activation offload, recomputation, and PCIe transfers under a peak GPU-memory budget, so limited H100 memory is used for useful training work instead of idle slack.**

[Quick Start](#quick-start) | [LAZY Alpha](#lazy-train-alpha-qwen36-27b--metamathqa) | [Resource Scheduling](#resource-scheduling-core) | [Supported Models](#supported-models) | [Acknowledgement](#acknowledgement)

</div>

---

## What Is LAZY-Train?

LAZY stands for **Limited-resource Allocation toward Zero-waste Yield Optimization**.

In plain terms: for a fixed GPU memory cap, batch size, sequence length, CPU RAM,
and PCIe bandwidth, LAZY-Train asks where each layer's activation should live and
when it should move. Some activations stay on GPU, some are offloaded to CPU, and
some are recomputed. The schedule is solved before training and then executed by
the training runtime.

The current alpha focuses on Qwen3.6-27B SFT on MetaMathQA with batch size 72. It
keeps a MegaTrain-compatible baseline in the same repo so throughput, TFLOPS,
loss, and EM can be compared under the same data split and optimizer.

## Relationship To MegaTrain And LlamaFactory

- [MegaTrain](https://github.com/DLYuanGod/MegaTrain) is the upstream system this
  repository builds on. LAZY-Train keeps MegaTrain's RAM-centric, layer-streaming
  training architecture and adds an optimization-based resource scheduler on top.
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) informs the data and
  template conventions used here. LAZY-Train keeps the LlamaFactory-style
  `dataset_info.json` workflow and Qwen-compatible SFT formatting conventions.

## News

- **4/17/2026:** Multi-GPU data parallelism — 4x H100 achieves **4x linear speedup** over single GPU. No NCCL required — workers read from shared memory independently. Thanks to [@ckgresla](https://github.com/ckgresla) for the initial multi-GPU PR that inspired this implementation!
- **4/12/2026:** Fully integrated with the [VERL](https://github.com/verl-project/verl) framework — single H100 GPU GRPO training for Qwen3.5-27B. See [RL Training](#rl-training-grpo).


## Features

- **Optimization-based scheduling** -- Uses a PySCIPOpt schedule to choose GPU checkpoints, CPU activation offload, and recomputation under a peak memory cap
- **Explicit PCIe modeling** -- Puts activation H2D/D2H and parameter/gradient transfer into the same bandwidth-aware resource model
- **Compute-communication overlap** -- The core difference from the baseline is to schedule CPU-GPU transfers into GPU compute windows, minimizing exposed communication that would otherwise leave the GPU waiting
- **Alpha baseline parity** -- Provides matched MegaTrain baseline and LAZY peak70 configs for Qwen3.6-27B / MetaMathQA / batch 72
- **Alpha+ hybrid 8-bit fast clip** -- Adds a switchable `hybrid_adamw_8bit` experiment version that keeps DeepSpeed CPUAdam as the speed path, assigns a small parameter slice to CPU 8-bit AdamW state, and enables fast foreach grad clipping
- **Single GPU, Massive Models** -- Train 120B+ models on one GPU by leveraging CPU RAM for parameter storage
- **Multi-GPU Data Parallelism** -- Scale to multiple GPUs with super-linear speedup via spawn-based workers (no NCCL)
- **Universal Model Support** -- Any HuggingFace decoder-only model works out of the box via `AutoModelForCausalLM`
- **Hybrid Architecture** -- Automatic handling of mixed attention (linear + full) and MoE layers
- **LlamaFactory-style Data** -- Flexible `dataset_info.json` registry with alpaca/sharegpt format support
- **1.84x Faster** -- Outperforms DeepSpeed ZeRO-3 on 14B models through pipelined double-buffered execution
- **YAML Configuration** -- Easy model/dataset/hyperparameter setup with 25+ ready-made configs

## Quick Start

```bash
# Install
git clone https://github.com/DataArcTech/LazyTrain.git
cd LazyTrain
uv venv
uv pip install -e .

# SFT: Train with built-in demo data
python examples/sft/train.py --config examples/sft/configs/llama3_8b.yaml

# SFT: Train any supported model
python examples/sft/train.py --config examples/sft/configs/qwen3_5_27b.yaml

# SFT: Multi-GPU data parallel (no NCCL needed)
python examples/sft/train.py --config examples/sft/configs/qwen_7b_4gpu.yaml

# RL (GRPO): Single-GPU GRPO via VERL + the MegaTrain-compatible engine + SGLang
CUDA_VISIBLE_DEVICES=0 bash examples/rl/run_qwen2_5_7b_megatrain.sh
```

## LAZY-Train Alpha: Qwen3.6-27B + MetaMathQA

This alpha compares the MegaTrain baseline against LAZY-Train on the same
Qwen3.6-27B / MetaMathQA 70-30 setup:

| Version | Run | Config | Runner |
|:--------|:----|:-------|:-------|
| Baseline | MegaTrain-compatible fixed checkpoint baseline | `examples/sft/configs/qwen3_6_27b_metamathqa_b72_baseline.yaml` | `scripts/run_qwen3_6_27b_metamathqa_b72_baseline_tmux.sh` |
| Alpha | LAZY-Train peak70 PySCIPOpt schedule | `examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70.yaml` | `scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_tmux.sh` |
| 8bit | LAZY peak70 + hybrid 8-bit + fast grad clip | `examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit.yaml` | `scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_tmux.sh` |

The LAZY schedule used by the alpha run is:

```bash
schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_pcie_pool.json
```

The three current comparison runs use:

- Model: `/data1/dataarc/models/Qwen3.6-27B`
- Dataset split: `data/metamathqa_modelscope_70_30/train` and `data/metamathqa_modelscope_70_30/test`
- Batch size: `72`
- Sequence length: `1024`
- Optimizer: DeepSpeed CPUAdam
- Eval: initial `0.1 * test` before training, then sampled `10000` test examples every `0.1` epoch
- W&B project: `LazyTrain`

The 8bit version switches are ordinary YAML fields:

```yaml
optimizer:
  type: "hybrid_adamw_8bit"  # off: deepspeed_adam; full slow 8-bit: cpu_adamw_8bit
  eight_bit_fraction: 0.02   # target fraction assigned to CPU 8-bit AdamW state
  fast_grad_clip: true       # off: false, use stable reference CPU grad clipping
```

The 8bit config keeps DeepSpeed CPUAdam for almost all parameters, uses a small
8-bit optimizer-state slice, and enables fast grad clipping. In the GPU2 one-step
smoke it improved LAZY alpha from `119.18s` to `98.70s` per step and reduced CPU
RSS from `361.41GB` to `354.33GB`. The full CPU AdamW 8-bit config remains in the
repo for memory modeling and correctness smoke tests, but it is not the default
throughput path yet.

Current Qwen3.6-27B / MetaMathQA / batch-72 results are tracked as three
versions:

| Version | Status | Peak GPU / CPU | Avg step | Avg TFLOPS | Last-100 tokens/s | Test eval loss |
|:--------|:-------|:---------------|:---------|:-----------|:------------------|:---------------|
| Baseline | Complete, 3841 steps | `60.40GB / 339.99GB` | `67.451s` | `176.9` | `1075.8` | `0.2854` |
| Alpha | Partial, 1044/3841 steps | `68.84GB / 362.01GB` | `61.750s` | `193.2` | `1197.9` | `0.1260` at step 768 |
| 8bit | Complete, 3841 steps | `68.84GB / 360.23GB` | `54.374s` | `219.3` | `1331.8` | `0.1187` |

Compared with the completed baseline, alpha is about `+9.2%` TFLOPS on its
partial run, and the completed 8bit version is about `+24.0%` TFLOPS. The current
8bit result means `hybrid_adamw_8bit` with `eight_bit_fraction: 0.02` and
`fast_grad_clip: true`; it is not the slower full CPU 8-bit AdamW path.

Detailed source files, W&B run IDs, and notes are in
[`docs/superpowers/specs/2026-07-12-lazy-train-three-versions-results.zh.md`](docs/superpowers/specs/2026-07-12-lazy-train-three-versions-results.zh.md).

Prepare the MetaMathQA 70-30 split if it is not already present:

```bash
cd /data2/dataarc/wuxiaojun/RL/LazyTrain
PATH=.venv/bin:$PATH .venv/bin/python3 scripts/prepare_metamathqa_modelscope_70_30.py \
  --output data/metamathqa_modelscope_70_30
```

Start the baseline in tmux:

```bash
cd /data2/dataarc/wuxiaojun/RL/LazyTrain
GPU_ID=3 ./scripts/run_qwen3_6_27b_metamathqa_b72_baseline_tmux.sh
```

Start LAZY-Train peak70 in tmux:

```bash
cd /data2/dataarc/wuxiaojun/RL/LazyTrain
GPU_ID=2 ./scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_tmux.sh
```

Optional overrides:

```bash
GPU_ID=2 \
WANDB_PROJECT=LazyTrain \
WANDB_API_KEY=... \
RUN_STAMP=my_run \
./scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_tmux.sh
```

Monitor a run:

```bash
tmux list-sessions
tmux attach -t <session>
tail -f logs/<run>.log
tail -f metrics/<run>.jsonl
nvidia-smi
```

The runner scripts create timestamped logs, metrics, and final output
directories. They also export `PATH=.venv/bin:$PATH`, which is required for
DeepSpeed CPUAdam to find `ninja`.

Run the 8-bit optimizer smoke test:

```bash
cd /data2/dataarc/wuxiaojun/RL/LazyTrain
GPU_ID=2 \
CONFIG=examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_smoke.yaml \
NUM_STEPS=1 \
./scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_tmux.sh
```

The full 8-bit optimizer runner refuses multi-step runs unless
`ALLOW_SLOW_8BIT_FULL=1` is set. The current CPU 8-bit optimizer saves CPU
optimizer-state memory and now has a fused C++ kernel, but it is still an
experimental memory-compression path rather than the default throughput path.
This guard is intentional so long 8-bit runs are not launched by accident.

Run the hybrid 8-bit smoke test:

```bash
cd /data2/dataarc/wuxiaojun/RL/LazyTrain
GPU_ID=2 \
CONFIG=examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_smoke.yaml \
NUM_STEPS=1 \
./scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_tmux.sh
```

Run the full 8bit version:

```bash
cd /data2/dataarc/wuxiaojun/RL/LazyTrain
GPU_ID=2 ./scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_tmux.sh
```

Final model export happens after `num_steps` finishes. The current alpha configs
do not save a model at every eval interval.

## Resource Scheduling Core

LAZY-Train models training as a small operations-research problem:

- **Decision variables:** which layer boundaries become checkpoints, which
  checkpoints stay on GPU, which are offloaded to CPU, and where H2D/D2H transfer
  work is placed. The 8-bit optimizer variant also sets the optimizer-state
  memory mode used when deriving available CPU activation space.
- **Hard constraints:** peak GPU memory cap, CPU activation capacity, layer order,
  checkpoint reachability, and shared PCIe bandwidth windows.
- **Objective:** minimize training-step cost from recomputation and exposed
  communication while keeping memory below the configured cap.

The alpha schedule is generated with PySCIPOpt and stored as:

```bash
schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_pcie_pool.json
```

The experimental 8-bit optimizer schedule is:

```bash
schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_pcie_pool.json
```

Estimate a new model before training:

```bash
.venv/bin/python3 scripts/estimate_lazy_train_plan.py \
  --model /path/to/hf/model-or-config-dir \
  --gpu-memory-gb 80 \
  --cpu-memory-budget-gb 360 \
  --h2d-bandwidth-gbps 12 \
  --d2h-bandwidth-gbps 12
```

See `docs/superpowers/specs/2026-07-10-lazy-train-resource-estimator-tool.zh.md`
for Qwen 27B and GPT-OSS-120B examples.

For the current peak70 alpha, the modeled cap is 70GB on an 80GB H100, leaving
headroom for allocator fragmentation, kernels, and runtime buffers.

## Supported Models

| Model Family | Model Sizes | Architecture |
|:-------------|:------------|:-------------|
| [Qwen2/Qwen2.5](https://huggingface.co/Qwen) | 0.5B/1.5B/3B/7B/14B/32B/72B | Dense |
| [Qwen3](https://huggingface.co/Qwen) | 0.6B/1.7B/4B/8B/14B/32B | Dense |
| [Qwen3.5](https://huggingface.co/Qwen) | 0.8B/2B/4B/9B/27B | Hybrid (linear+full attn) |
| [Qwen3.5 MoE](https://huggingface.co/Qwen) | 35B-A3B/122B-A10B/397B-A17B | Hybrid + MoE |
| [Qwen3-Next](https://huggingface.co/Qwen) | 80B-A3B | Hybrid + MoE |
| [Llama 2](https://huggingface.co/meta-llama) | 7B/13B/70B | Dense |
| [Llama 3/3.1/3.2/3.3](https://huggingface.co/meta-llama) | 1B/3B/8B/70B | Dense |
| [Llama 4](https://huggingface.co/meta-llama) | Scout-17B-16E/Maverick | MoE |
| [Mistral](https://huggingface.co/mistralai) | 7B | Dense |
| [Mixtral](https://huggingface.co/mistralai) | 8x7B/8x22B | MoE |
| [DeepSeek (LLM/Code/R1)](https://huggingface.co/deepseek-ai) | 7B/16B/67B | Dense |
| [Phi-3/Phi-4](https://huggingface.co/microsoft) | 3.8B/14B | Dense |
| [Gemma 2/3](https://huggingface.co/google) | 2B/7B/9B/27B | Dense |
| [GLM-4/GLM-4.5](https://huggingface.co/THUDM) | 9B/32B | Dense |
| [InternLM 2/2.5](https://huggingface.co/internlm) | 7B/20B | Dense |
| [Yi 1.5](https://huggingface.co/01-ai) | 6B/9B/34B | Dense |
| [Baichuan 2](https://huggingface.co/baichuan-inc) | 7B/13B | Dense |
| [GPT-OSS](https://huggingface.co/openai) | 20B/120B | Dense |
| **Vision-Language Models (VLM)** | | |
| [Qwen2-VL/Qwen2.5-VL](https://huggingface.co/Qwen) | 2B/7B/72B | VLM (ViT + LLM) |
| [Qwen3-VL](https://huggingface.co/Qwen) | 2B/4B/8B/32B | VLM (ViT + LLM) |
| [Qwen3.5-VL](https://huggingface.co/Qwen) | 7B+ | VLM (ViT + Hybrid LLM) |
| [LLaVA/LLaVA-NeXT](https://huggingface.co/llava-hf) | 7B/13B/34B | VLM |
| [InternVL 2/2.5](https://huggingface.co/OpenGVLab) | 2B/8B/26B/76B | VLM |
| [Gemma 3 VL](https://huggingface.co/google) | 4B/12B/27B | VLM |
| [GLM-4V](https://huggingface.co/THUDM) | 9B | VLM |
| [MiniCPM-V](https://huggingface.co/openbmb) | 2B/8B | VLM |
| [Llama 4 VL](https://huggingface.co/meta-llama) | Scout/Maverick | VLM + MoE |
| Any HF decoder-only model | Any size | Auto-detected |
| Any HF VLM model | Any size | Auto-detected |

> LAZY-Train inherits MegaTrain's HuggingFace `AutoModelForCausalLM` / `AutoModelForImageTextToText` model discovery. Both LLM and VLM models are supported without code changes. Vision encoders are CPU-offloaded just like decoder layers — GPU only holds what's currently computing.

## Data Preparation

LAZY-Train keeps a **LlamaFactory-compatible data system** with flexible format support.

### Option 1: Dataset Registry (Recommended)

Register datasets in [`data/dataset_info.json`](data/dataset_info.json) and reference by name:

```yaml
dataset:
  name: "alpaca_en_demo"    # name from dataset_info.json
  dataset_dir: "data"
  max_seq_len: 1024
```

Supports **alpaca format**, **sharegpt format**, local JSON/JSONL files, and HuggingFace Hub datasets. See [`data/README.md`](data/README.md) for details.

### Option 2: Direct Path (Legacy)

```yaml
dataset:
  path: "/path/to/arrow/dataset"
  query_field: "query"
  response_field: "response"
```

### Provided Datasets

| Dataset | Source | Format |
|:--------|:-------|:-------|
| [alpaca_en_demo](data/alpaca_en_demo.json) | Built-in | Alpaca |
| [MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA) | HuggingFace Hub | Alpaca |
| [Open-Platypus](https://huggingface.co/datasets/garage-bAInd/Open-Platypus) | HuggingFace Hub | Alpaca |
| [MathInstruct](https://huggingface.co/datasets/TIGER-Lab/MathInstruct) | HuggingFace Hub | Alpaca |
| [CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) | HuggingFace Hub | Alpaca |
| [ShareGPT4](https://huggingface.co/datasets/shibing624/sharegpt_gpt4) | HuggingFace Hub | ShareGPT |
| [UltraChat-200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | HuggingFace Hub | ShareGPT |
| [OpenThoughts-114k](https://huggingface.co/datasets/llamafactory/OpenThoughts-114k) | HuggingFace Hub | ShareGPT |
| [OpenR1-Math-94k](https://huggingface.co/datasets/llamafactory/OpenR1-Math-94k) | HuggingFace Hub | ShareGPT |

## Configuration

> [!CAUTION]
> **Do NOT guess the `batch_size`!** Use our resource calculator to find the optimal batch size for your hardware. Wrong batch size leads to OOM or wasted GPU utilization.
> ```bash
> python scripts/calc_resource.py
> ```

```yaml
model:
  name: "Qwen/Qwen3.5-27B"
  dtype: "bfloat16"
  attn_implementation: "flash_attention_2"

dataset:
  name: "metamath"
  max_seq_len: 1024

training:
  batch_size: 64       # <-- Use calc_resource.py to determine this!
  num_steps: 500
  learning_rate: 1.0e-5

optimizer:
  type: "deepspeed_adam"
```

See [`examples/sft/configs/`](examples/sft/configs/) for ready-made SFT configurations.
See [`examples/rl/`](examples/rl/) for GRPO training scripts (VERL + the MegaTrain-compatible engine).

| Config | Model | Architecture |
|:-------|:------|:-------------|
| `qwen_7b.yaml` | Qwen 2.5 7B | Dense |
| `qwen3_8b.yaml` | Qwen 3 8B | Dense |
| `qwen3_5_27b.yaml` | Qwen 3.5 27B | Hybrid (linear+full attn) |
| `qwen3_next_80b.yaml` | Qwen3-Next 80B-A3B | Hybrid + MoE |
| `glm4_flash.yaml` | GLM-4.7-Flash | MoE |
| `llama3_8b.yaml` | Llama 3.1 8B | Dense |
| `gpt_oss_20b.yaml` | GPT-OSS 20B | MoE |


## RL Training (GRPO)

LAZY-Train keeps MegaTrain's **single-GPU RL post-training** path via GRPO (Group Relative Policy Optimization), fully integrated with the [VERL](https://github.com/verl-project/verl) framework.

### Architecture

On a single GPU, three components coexist without weight reloading:

| Component | Where | GPU Memory |
|:----------|:------|:-----------|
| **SGLang (FP8)** | GPU — rollout inference | ~3.5 GB/B params (FP8 weights + KV cache) |
| **LAZY/MegaTrain engine** | CPU→GPU — actor & ref training | ~4-9 GB transient (layer-by-layer streaming) |
| **VERL** | Orchestration — data, advantages, logging | Minimal |

The inherited MegaTrain engine stores all parameters and optimizer states in CPU RAM (~12 GB per 1B params). The GPU only holds one layer at a time during training, while SGLang's FP8 model weights stay resident for fast rollout generation.

### Quick Start

```bash
# Qwen2.5-7B — recommended starting point (fast iteration, fits easily on 80GB)
CUDA_VISIBLE_DEVICES=0 bash examples/rl/run_qwen2_5_7b_megatrain.sh

# Qwen3.5-27B — full-scale single-GPU GRPO
CUDA_VISIBLE_DEVICES=0 bash examples/rl/run_qwen3_5_27b_megatrain.sh
```

Use a local model path instead of downloading from HuggingFace:

```bash
MODEL_PATH=/path/to/Qwen2.5-7B \
CUDA_VISIBLE_DEVICES=0 bash examples/rl/run_qwen2_5_7b_megatrain.sh
```

Override any parameter via Hydra CLI:

```bash
CUDA_VISIBLE_DEVICES=0 bash examples/rl/run_qwen2_5_7b_megatrain.sh \
    data.train_batch_size=16 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.actor.optim.lr=5e-7
```

### Tested Configurations (Single H100 80GB, GSM8K)

| Model | Batch Size | n | GPU Memory | Time/Step | Throughput |
|:------|:-----------|:--|:-----------|:----------|:-----------|
| Qwen2.5-7B | 8 | 2 | ~62 GB | ~60s | ~120 tok/s |
| Qwen3.5-27B | 2 | 2 | ~50 GB | ~230s | ~24 tok/s |

### Configuration Reference

All parameters are standard VERL Hydra configs. Key MegaTrain-compatible engine knobs:

```bash
# Use MegaTrain as training backend (actor + reference)
model_engine=megatrain
actor_rollout_ref.actor.strategy=megatrain
actor_rollout_ref.ref.strategy=megatrain

# MegaTrain-compatible engine tuning
actor_rollout_ref.actor.megatrain.checkpoint_interval=4    # gradient checkpoint every N layers
actor_rollout_ref.actor.megatrain.num_grad_slabs=12        # async gradient buffer count
actor_rollout_ref.actor.megatrain.max_seq_len=1536         # max sequence length

# SGLang FP8 rollout
actor_rollout_ref.rollout.name=sglang
actor_rollout_ref.rollout.quantization=fp8
actor_rollout_ref.rollout.gpu_memory_utilization=0.5       # fraction for KV cache (after model weights)
```

See [`examples/rl/`](examples/rl/) for ready-to-run scripts.
See [`verl/workers/engine/megatrain/`](verl/workers/engine/megatrain/) for the engine implementation.

### Key Techniques

- **Double buffering** for overlapped CPU→GPU weight transfer
- **Per-layer structure grouping** for hybrid/MoE architectures
- **Gradient checkpointing** every K layers to reduce GPU memory
- **Async gradient collection** with slab pool and worker thread
- **FP8 quantized rollout** via SGLang for 2x memory savings on inference
- **ref_in_actor pointer swap** — zero-cost reference log-prob computation
- **HuggingFace native Flash Attention** integration
- **DeepSpeed CPUAdam** for 5-7x faster optimizer steps

## Installation

```bash
git clone https://github.com/DataArcTech/LazyTrain.git
cd LazyTrain
uv venv
uv pip install -e .

# Optional: faster attention & optimizer
uv pip install flash-attn
uv pip install flash-linear-attention causal-conv1d  # for Qwen3.5 linear attention
uv pip install deepspeed                              # for CPUAdam optimizer
uv pip install ninja                                  # for fused CPU 8-bit optimizer JIT builds

# Required for RL (GRPO) training
uv pip install verl                                   # VERL framework
uv pip install sglang[all]                            # SGLang rollout engine
```

## Troubleshooting

<details><summary><b>Out of Memory?</b></summary>

- Reduce `batch_size` in config
- Increase `checkpoint_interval`
- Reduce `max_seq_len`

</details>

<details><summary><b>Slow Training?</b></summary>

- Use `deepspeed_adam` optimizer (5-7x faster than PyTorch AdamW)
- Install Flash Attention
- Install `flash-linear-attention` + `causal-conv1d` for Qwen3.5 models
- Increase `num_workers` for data loading
- Treat `paged_adamw_8bit` as an experimental LazyTrain CPU optimizer path; it saves CPU state memory and uses a fused C++ CPU kernel when available, but DeepSpeed CPUAdam remains the default speed path

</details>

<details><summary><b>New Model Not Working?</b></summary>

- Ensure it's a decoder-only model (not encoder-decoder like T5)
- Check `trust_remote_code: true` in config if the model requires it
- Try `attn_implementation: "sdpa"` or `"eager"` if flash attention fails

</details>

## Citation

If you use the inherited MegaTrain engine in your research, please cite the
upstream MegaTrain paper:

```bibtex
@misc{yuan2026megatrainprecisiontraining100b,
      title={MegaTrain: Full Precision Training of 100B+ Parameter Large Language Models on a Single GPU}, 
      author={Zhengqing Yuan and Hanchi Sun and Lichao Sun and Yanfang Ye},
      year={2026},
      eprint={2604.05091},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2604.05091}, 
}
```

## Acknowledgement

This project benefits from the following open-source works:

- [MegaTrain](https://github.com/DLYuanGod/MegaTrain) -- LAZY-Train is built on top of MegaTrain's RAM-centric, layer-streaming training architecture. We keep MegaTrain as the baseline and extend it with memory/PCIe-aware resource scheduling.
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) -- Our data loading system (`dataset_info.json` registry, alpaca/sharegpt format support), Qwen SFT template conventions, and optimizer alias names such as `paged_adamw_8bit` are inspired by LlamaFactory's practical training workflow. Thanks to [@hiyouga](https://github.com/hiyouga) and all contributors.
- [VERL](https://github.com/verl-project/verl) -- RL post-training framework. The inherited MegaTrain engine integrates as a VERL training backend for single-GPU GRPO/PPO/DPO training.
- [HuggingFace Transformers](https://github.com/huggingface/transformers) -- Universal model loading and native Flash Attention integration.
- [DeepSpeed](https://github.com/microsoft/DeepSpeed) -- SIMD-accelerated CPUAdam optimizer.
- [Flash Attention](https://github.com/Dao-AILab/flash-attention) -- Memory-efficient attention and cross-entropy loss.
- [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) -- Efficient linear attention kernels for hybrid models like Qwen3.5.

## License

This repository is licensed under the [Apache-2.0 License](LICENSE).
