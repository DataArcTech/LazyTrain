# LAZY-Train Design

Title: LAZY-Train: Limited-resource Allocation toward Zero-waste Yield Optimization in Large Language Model Training

## Status

Draft for review. This document captures the first development direction before changing MegaTrain's training core.

## Current Baseline

The current reproduction baseline is Qwen3.6-27B SFT on the ModelScope MetaMathQA 70/30 split:

- Model: `/data1/dataarc/models/Qwen3.6-27B`
- Dataset split: train `276499`, test `118501`
- Batch size: `72`
- Max sequence length: `1024`
- Steps per epoch: `3841`
- Validation: sampled `10000` examples from test, every `0.1` epoch
- Optimizer: DeepSpeed CPUAdam
- W&B project: `LazyTrain`

The healthy GPU3 baseline currently runs with the same protocol at roughly `1110-1130 tokens/s` and `180 TFLOPS`.

GPU7 was tested with the same protocol and batch size. It reached only about `493 tokens/s` and `80 TFLOPS` because `SW Thermal Slowdown` became active, the temperature reached `88-89C`, and SM clock fell to about `345 MHz`. GPU7 is therefore not valid for fair algorithm comparison until the thermal issue is fixed.

## Problem

MegaTrain currently uses a fixed memory policy in the CPU-master path:

- It keeps CPU master parameters.
- It uses double-buffered GPU flat parameter buffers.
- It stores forward checkpoints at a fixed `checkpoint_interval`.
- During backward, each checkpoint block is recomputed before gradients are produced.
- It overlaps parameter H2D copies, compute, and gradient D2H copies through CUDA streams and pinned buffers.

This is robust, but the fixed policy can waste resources:

- GPU memory may have room for more than one or two active layers.
- Fixed activation checkpointing may recompute more than necessary.
- CPU activation offload may be beneficial when recomputation is expensive and transfer can be overlapped.
- Communication exposed on the critical path directly reduces yield.

## Goal

Build LAZY-Train as an optimization-guided scheduler for MegaTrain's CPU-master training path.

The first version should improve or at least faithfully reproduce the existing baseline while adding the machinery needed to optimize:

- Layer residency windows.
- Activation checkpoint, offload, or recompute decisions.
- H2D/D2H communication overlap.
- GPU memory use.
- Effective training yield, measured primarily by tokens/s and TFLOPS.

## Non-Goals

The first version will not claim online dynamic scheduling.

It will not replace the current CPU-master trainer with `infinity/scheduler/sliding_window.py`, because that file moves modules with `.to(cuda)` and does not use the optimized flat-buffer/template execution path currently used by `infinity/model/cpu_master.py`.

It will not compare algorithms on GPU7 while GPU7 is thermally throttled.

## Proposed Approach

Use an offline optimization stage to produce a schedule, then execute the schedule in the existing CPU-master path.

The implementation should be incremental:

1. Add profiling export for per-layer costs.
2. Add a schedule schema that can express the current fixed policy.
3. Add a PySCIPOpt solver that generates checkpoint/offload/recompute choices for a small horizon.
4. Add a schedule interpreter in `cpu_master.py`.
5. Compare against the fixed `checkpoint_interval=4` baseline on the same model, data, batch size, and healthy GPU.

## Schedule Model

The first schedule schema should be JSON/YAML and explicit enough to debug:

```yaml
version: 1
num_layers: 64
checkpoint_policy:
  type: explicit
  checkpoints: [0, 4, 8, 12, 16]
activation_policy:
  layer_0: checkpoint_gpu
  layer_1: recompute
  layer_2: offload_cpu
layer_window:
  forward_prefetch_distance: 1
  backward_prefetch_distance: 1
metadata:
  batch_size: 72
  max_seq_len: 1024
```

The current MegaTrain behavior can be represented as:

- Checkpoint every 4 layers.
- Recompute intermediate activations within each block.
- Use existing double-buffered parameter transfer.

This gives a safe compatibility baseline before adding new policies.

## Optimization Formulation

Let layers be indexed by `i`, and time stages include forward, recompute, and backward.

Decision variables:

- `c_i`: whether activation after layer `i` is checkpointed.
- `o_i`: whether activation after layer `i` is offloaded to CPU.
- `r_i`: whether activation after layer `i` is recomputed.
- `x_{i,t}`: whether layer `i` parameters are resident on GPU at stage `t`.
- `p_{i,t}`: whether layer `i` parameters are prefetched at stage `t`.
- `e_{i,t}`: whether layer `i` parameters are evicted at stage `t`.

Constraints:

- GPU memory at every stage must fit:
  `param_residency + activation_residency + gradient_buffers + fixed_modules <= GPU_memory_budget`
- CPU memory must fit offloaded activations and optimizer state.
- Backward for layer `i` requires the layer parameters and its input activation.
- Each activation must be supplied by exactly one source: GPU checkpoint, CPU offload reload, or recompute.
- Prefetch and offload bandwidth use cannot exceed measured H2D/D2H bandwidth.
- Dependency order follows forward and reverse backward layer order.

Objective:

```text
minimize
    total_step_time
  + exposed_h2d_time
  + exposed_d2h_time
  + recompute_time
  + gpu_idle_penalty
  + unused_memory_penalty
```

The reported yield can be:

```text
yield = effective_tokens_per_second
```

and diagnostic waste can be:

```text
waste = exposed_comm_time + gpu_idle_time + unnecessary_recompute_time + unused_memory_penalty
```

## PySCIPOpt Plan

The first solver should target a small and stable problem:

- Use one batch shape: `batch_size=72`, `max_seq_len=1024`.
- Use layer-level costs from profiling or logs.
- Solve only activation checkpoint/offload/recompute placement first.
- Keep the current double-buffered parameter transfer path unchanged.

A later version can add layer residency window optimization and rolling-horizon re-optimization.

## Code Touch Points

Likely files:

- `infinity/model/cpu_master.py`: schedule-aware forward/backward execution.
- `infinity/config/training.py`: schedule config fields.
- `infinity/config/yaml_loader.py`: load schedule config.
- `infinity/profiler.py` or a new `infinity/scheduler/profile.py`: export per-layer cost model.
- New `infinity/scheduler/lazy_train.py`: schedule schema, validation, and solver interface.
- New `scripts/solve_lazy_train_schedule.py`: run PySCIPOpt offline and emit a schedule file.

## Metrics

Every run should log:

- train loss
- eval loss
- eval ppl
- final full-test EM
- tokens/s
- TFLOPS
- step time
- forward time
- backward time
- eval time
- GPU peak memory
- CPU RSS
- exposed communication time if measured
- recompute time if measured
- schedule metadata

## Fairness Rules

Any LAZY-Train comparison must match the baseline:

- Same model path.
- Same train/test split.
- Same batch size, especially `batch_size=72`.
- Same max sequence length.
- Same optimizer.
- Same eval protocol.
- Same healthy hardware class.

GPU7 should not be used for throughput comparisons until its thermal throttling is resolved.

## Open Questions

1. Should version 1 optimize only activation placement, or also parameter residency window size?
2. Should CPU activation offload be enabled in the first version, or modeled first and executed second?
3. Should the first implementation target a healthy replacement GPU for fair throughput comparison, or run only short correctness smoke tests until GPU7 is repaired?
