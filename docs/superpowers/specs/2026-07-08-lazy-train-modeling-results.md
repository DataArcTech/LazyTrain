# LAZY-Train Modeling and Theoretical Results

Date: 2026-07-08

Related design draft: `docs/superpowers/specs/2026-07-08-lazy-train-design.md`

## Overlap-Aware Update

Second update: parameter H2D and gradient D2H are now modeled as mandatory
traffic in the same PCIe resource pool as activation offload/reload.

The current PCIe-pool constraint is:

```text
mandatory_d2h_w + activation_d2h_w <= d2h_capacity_w + exposed_d2h_w
mandatory_h2d_w + activation_h2d_w <= h2d_capacity_w + exposed_h2d_w
```

For the Qwen3.6-27B schedules, one transformer layer is estimated at
`0.615253 GiB` of BF16 parameters. The new PCIe-pool solves use
`window_ms_scale=5.0` and `capacity_fraction=1.0`.

Latest PCIe-pool schedules:

| Schedule | SCIP status | Modeled peak | GPU ckpt | CPU offload | Activation exposed | Mandatory exposed | Objective |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCIe-pool peak70 | `timelimit` | `70.000GB` | `30` | `22` | `0.0ms` | `0.0ms` | `182.0005` |
| PCIe-pool peak68 | `timelimit` | `68.000GB` | `27` | `22` | `0.0ms` | `0.0ms` | `224.0005` |

The no-mandatory control with the same large communication windows offloads
`62` activation boundaries and reaches near-zero objective, which is clearly
too optimistic. With mandatory parameter/gradient traffic in the pool, CPU
offload drops to `22`, showing that PCIe contention is now active in the model.

The Chinese document
`docs/superpowers/specs/2026-07-08-lazy-train-modeling-results.zh.md`
contains the latest full formulation and should be treated as the current
working note.

The sections below are kept as historical notes from earlier modeling passes.
They are superseded by the PCIe-pool formulation above.

### Historical: Previous activation-only overlap note

The latest solver version no longer treats CPU activation offload as a fixed
round-trip communication penalty. It adds overlap-aware H2D/D2H communication
window variables:

```text
d_{i,w} >= 0: D2H bytes for boundary i assigned to compute window w
h_{i,w} >= 0: H2D bytes for boundary i assigned to compute window w
u_w >= 0: exposed D2H bytes in window w
v_w >= 0: exposed H2D bytes in window w
```

The new objective is:

```text
minimize
    recompute_cost
  + exposed_d2h_bytes / d2h_bandwidth
  + exposed_h2d_bytes / h2d_bandwidth
  + checkpoint_penalty
```

In plain words: CPU offload is now charged only when the activation transfer
does not fit into available compute-overlap windows. Hidden communication is
not penalized as step-time waste.

Latest schedules, using `12 GB/s` H2D/D2H bandwidth and `0.5` activation
communication capacity fraction:

| Schedule | SCIP status | Modeled peak | GPU ckpt | CPU offload | Exposed comm | Objective |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| old peak70 fixed penalty | `optimal` | `70.000GB` | `30` | `0` | N/A | `490.0003` |
| new peak70 overlap-aware | `timelimit` | `70.000GB` | `30` | `7` | `0.0ms` | `392.0004` |
| old peak68 fixed penalty | `optimal` | `68.000GB` | `27` | `0` | N/A | `532.0003` |
| new peak68 overlap-aware | `optimal` | `68.000GB` | `27` | `7` | `0.0ms` | `434.0003` |

Compared with the current-style fixed4 full-recompute objective `992.0002`,
new peak70 reduces modeled objective by `60.48%`, and new peak68 reduces it by
`56.25%`. Compared with the old capped fixed-penalty schedules, the new model
improves peak70 by `20.00%` and peak68 by `18.42%`.

The Chinese document
`docs/superpowers/specs/2026-07-08-lazy-train-modeling-results.zh.md`
contains the updated full formulation and should be treated as the current
working note.

## Historical: Original Summary

This document records the current LAZY-Train optimization model, the PySCIPOpt
schedule results, and the theoretical throughput/TFLOPS improvement compared
with the current MegaTrain baseline.

The current implementation is not an online dynamic scheduler yet. It is an
offline optimization stage:

1. Build a mathematical schedule problem.
2. Use PySCIPOpt to solve the schedule.
3. Save the schedule as JSON.
4. Let MegaTrain's CPU-master trainer execute that schedule.

In plain words: we first ask an optimizer to decide which activations should be
kept, which should be recomputed, and which could be offloaded. Then the trainer
follows that decision during training.

The best currently generated safe candidate is the `peak <= 70GB` schedule:

- Model: Qwen3.6-27B
- Batch size: `72`
- Sequence length: `1024`
- Layers: `64`
- Modeled peak cap: `70GB`
- GPU activation checkpoints: `30`
- CPU activation offload checkpoints: `0`
- SCIP status: `optimal`
- Recompute objective: `490.0003`

Compared with the current GPU3 baseline, the optimizer reduces the modeled
recompute objective from `992.0002` to `490.0003`, a `50.6%` reduction in
recompute work. End-to-end training is not expected to speed up by `2x`, because
recompute is only one part of the step. Using the current baseline metrics as
the anchor, the reasonable theoretical range is:

| Estimate | Step time | Tokens/s | TFLOPS | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Current GPU3 baseline | `66.40s` | `1110.4` | `179.5` | `1.00x` |
| Conservative peak70 estimate | `62.82s` | `1173.6` | `189.7` | `1.057x` |
| Optimistic peak70 estimate | `50.61s` | `1456.7` | `235.5` | `1.312x` |

The conservative estimate assumes only the extra recompute forward work is
reduced. The optimistic estimate assumes the backward/recompute-related part of
the step scales with the objective. Real throughput should be measured by an
actual peak70 run.

## Historical: Baseline Context

The fair comparison target is the running GPU3 baseline:

- Repository: `/data2/dataarc/wuxiaojun/RL/MegaTrain`
- Model: `/data1/dataarc/models/Qwen3.6-27B`
- Dataset: ModelScope MetaMathQA, 70/30 split
- Train size: `276499`
- Test size: `118501`
- Batch size: `72`
- Max sequence length: `1024`
- Steps per epoch: `3841`
- Optimizer: DeepSpeed CPUAdam
- Hardware baseline: GPU3
- W&B project: `LazyTrain`

The current GPU3 baseline uses MegaTrain's native fixed checkpointing:

- `checkpoint_interval = 4`
- No LAZY schedule JSON
- No zero-waste recompute flag
- Full recompute inside each checkpoint block

The latest stable baseline window from
`metrics/qwen3_6_27b_metamathqa_70_30_cpuadam_train_20260707_203927.jsonl`
has:

| Metric | Value |
| --- | ---: |
| Mean step time, last 20 logged steps | `66.40s` |
| Mean tokens/s, last 20 logged steps | `1110.4` |
| Mean TFLOPS, last 20 logged steps | `179.5` |
| Mean forward time | `7.07s` |
| Mean backward time | `31.20s` |
| GPU peak | `60.40GB` |
| GPU reserved | `65.63GB` |

## Historical: Concepts in Plain Language

### Activation

An activation is the intermediate tensor produced by a layer during forward.
Backward needs these tensors to compute gradients.

Plain language: it is the "scratch result" from each layer. If we keep it, we
save time later. If we throw it away, we save memory now but may need to compute
it again later.

### Layer Boundary

Layer boundary `i` means the activation after layer `i`.

Plain language: if the model is a chain of layers, a boundary is the gap between
two layers where we can decide whether to keep the tensor.

### Checkpoint

A checkpoint means keeping an activation for backward.

Plain language: it is like saving a game before a hard level. Later, we can
continue from that save instead of replaying everything from the start.

### Recompute

Recompute means rerunning forward layers during backward to recreate an
activation that was not saved.

Plain language: we throw away some scratch results to save memory, then redo
part of the work later.

### CPU Offload

CPU offload means moving an activation from GPU memory to CPU memory, then
copying it back to GPU when backward needs it.

Plain language: GPU memory is expensive and small, CPU memory is larger but
slower to access. Offload is putting something in a storage room and fetching it
later.

### Peak Memory Cap

The peak memory cap is a hard upper bound on modeled GPU memory.

Plain language: the optimizer is not allowed to create a schedule that needs
more than this memory budget. In this work we added `peak <= 68GB` and
`peak <= 70GB` variants.

### MILP

MILP means Mixed Integer Linear Programming. It is an optimization problem with
linear formulas and yes/no decisions.

Plain language: it is a spreadsheet-like optimization problem where some cells
must be `0` or `1`, meaning "do this" or "do not do this".

### PySCIPOpt

PySCIPOpt is the Python interface to SCIP, an optimization solver.

Plain language: we write down the rules and objective; SCIP searches for the
best valid schedule.

### Objective

The objective is the number that SCIP tries to minimize.

Plain language: lower objective means the schedule should waste less modeled
time. It is not exactly seconds. It is a cost proxy, mainly recompute cost plus
offload cost.

## Historical: Original Optimization Model

The current model is a shortest-path MILP over layer boundaries.

There are `N = 64` transformer layers, so boundaries are indexed from `0` to
`64`.

An edge `(s, e)` means:

- Boundary `s` is materialized.
- Boundary `e` is materialized.
- Layers `[s, e)` form one backward recompute block.
- The block length cannot exceed `max_segment_layers = 4`.

Plain language: the optimizer chooses how to split 64 layers into blocks. At
the start and end of every block, it must have a saved activation. Inside the
block, it can recompute what it did not save.

### Decision Variables

For every candidate block `(s, e)`:

```text
x_{s,e} in {0,1}
```

`x_{s,e} = 1` means the block from boundary `s` to boundary `e` is selected.

For every boundary `i`:

```text
c_i in {0,1}
g_i in {0,1}
o_i in {0,1}
```

Meanings:

- `c_i = 1`: boundary `i` is materialized as a checkpoint.
- `g_i = 1`: boundary `i` is kept on GPU.
- `o_i = 1`: boundary `i` is offloaded to CPU.

Plain language:

- `x_{s,e}` decides the block structure.
- `c_i` decides whether a boundary is saved.
- `g_i` decides whether the saved tensor stays on GPU.
- `o_i` decides whether the saved tensor goes to CPU.

### Flow Constraints

The selected edges must form one valid path from boundary `0` to boundary `64`:

```text
outgoing(0) = 1
incoming(0) = 0

incoming(64) = 1
outgoing(64) = 0

incoming(i) = c_i
outgoing(i) = c_i, for 0 < i < 64
```

Plain language: the optimizer must walk from the first layer to the last layer
without gaps or branches. A middle boundary is used only if one block ends there
and another block starts there.

### Checkpoint Type Constraint

Each checkpoint is either kept on GPU or offloaded to CPU:

```text
c_i = g_i + o_i
```

Boundary `0` and boundary `64` must stay on GPU:

```text
g_0 = 1
g_64 = 1
o_0 = 0
o_64 = 0
```

Plain language: every saved activation must have exactly one home. The first
and last boundary are special and are kept on GPU.

### GPU Activation Memory Constraint

The hard GPU activation budget is:

```text
sum_i g_i * activation_bytes <= activation_budget_bytes
```

For this Qwen3.6-27B setup:

```text
activation_bytes
  = batch_size * max_seq_len * hidden_size * dtype_bytes
  = 72 * 1024 * 5120 * 2
  = 754974720 bytes
  = 0.703125 GiB
```

The baseline fixed checkpoint count is:

```text
baseline_checkpoints = ceil(64 / 4) + 1 = 17
baseline_activation_memory = 17 * 0.703125 GiB = 11.953125 GiB
```

The absolute peak cap is converted to activation budget as:

```text
activation_budget =
    baseline_checkpoints * activation_bytes
  + max(0, peak_cap_gb - baseline_peak_gb) * GiB
```

Here `baseline_peak_gb = 60.4`.

So:

```text
peak70 activation budget = 11.953125 + (70 - 60.4) = 21.553125 GiB
peak68 activation budget = 11.953125 + (68 - 60.4) = 19.553125 GiB
```

Plain language: we start from the measured baseline memory, then give the
optimizer only the extra headroom between baseline peak and the requested cap.
This prevents it from blindly filling the whole 80GB card.

### Optional CPU Activation Memory Constraint

If CPU activation budget is set:

```text
sum_i o_i * activation_bytes <= cpu_activation_budget_bytes
```

In the current solved schedules, CPU offload is allowed but not selected.

Plain language: offload was available, but the cost model thinks copying
activations between CPU and GPU is currently more expensive than recomputing.

### Recompute Cost

For a selected block `(s, e)`, recompute cost is:

```text
sum layer_cost[j], for j in [s, e)
```

With zero-waste recompute enabled, the block tail is skipped:

```text
sum layer_cost[j], for j in [s, e - 1)
```

Plain language: in backward, the final output of a block is already the
checkpoint at the next boundary, so we do not need to recompute that last
layer's output. This is the "zero-waste" part.

### Objective

The current objective is:

```text
minimize
    sum selected_block_recompute_cost
  + cpu_offload_cost * number_of_cpu_offloaded_checkpoints
  + tiny_checkpoint_penalty * number_of_checkpoints
```

Plain language: the optimizer mainly tries to reduce recomputation. It may use
CPU offload only if the estimated copy cost is worthwhile. The tiny checkpoint
penalty breaks ties so it does not add useless checkpoints.

## Historical: Solved Schedules

All schedules below use:

- Batch size: `72`
- Max sequence length: `1024`
- Hidden size: `5120`
- Layers: `64`
- Activation size per boundary: `0.703125 GiB`
- CPU offload cost estimate: `125.83 ms` per activation
- Layer recompute base cost: `20 ms`

| Schedule | File | SCIP status | Modeled peak | Activation budget | Checkpoints | Blocks | CPU offload | Objective |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current-style fixed4 full recompute | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_fixed4_full_recompute.json` | `optimal` | N/A | `11.953GB` | `17` | `16` | `0` | `992.0002` |
| Fixed4 zero-waste ablation | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_fixed4_zero_waste.json` | `optimal` | N/A | `11.953GB` | `17` | `16` | `0` | `672.0002` |
| LAZY peak <= 70GB | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak70.json` | `optimal` | `70.000GB` | `21.553GB` | `30` | `29` | `0` | `490.0003` |
| LAZY peak <= 68GB | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak68.json` | `optimal` | `68.000GB` | `19.553GB` | `27` | `26` | `0` | `532.0003` |
| Old aggressive LAZY | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_gpu2.json` | `optimal` | uncapped | `27.553GB` | `39` | `38` | `0` | `364.0004` |

The old aggressive schedule has the lowest objective, but it is not safe enough
for the current environment. Its observed run reached about `75.17GB` peak and
failed later on GPU2 because another user's process occupied memory. Therefore,
the capped peak68/peak70 schedules are the safer candidates.

## Historical: Objective Improvement

Compared with the current-style fixed4 full recompute baseline:

| Schedule | Objective | Reduction |
| --- | ---: | ---: |
| fixed4 full recompute | `992.0002` | baseline |
| peak70 | `490.0003` | `50.60%` |
| peak68 | `532.0003` | `46.37%` |
| old aggressive | `364.0004` | `63.31%` |

Compared with the fixed4 zero-waste ablation:

| Schedule | Objective | Reduction |
| --- | ---: | ---: |
| fixed4 zero-waste | `672.0002` | baseline |
| peak70 | `490.0003` | `27.08%` |
| peak68 | `532.0003` | `20.83%` |
| old aggressive | `364.0004` | `45.83%` |

Plain language: peak70 saves a lot versus the currently running full recompute
baseline. If we first give baseline the zero-waste trick, peak70 still saves
additional recompute by using more memory for more checkpoints.

## Historical: Theoretical Throughput and TFLOPS

The training script computes TFLOPS as:

```text
TFLOPS = 6 * num_params * batch_size * max_seq_len / step_time / 1e12
```

So for a fixed model and fixed batch shape, TFLOPS moves in the same direction
as tokens/s. If step time decreases by `10%`, tokens/s and TFLOPS increase by
about `11.1%`.

### Baseline Anchor

Current GPU3 baseline, last 20 logged training steps:

```text
step_time = 66.40s
tokens/s  = 1110.4
TFLOPS    = 179.5
forward   = 7.07s
backward  = 31.20s
```

### Peak70 Conservative Estimate

This estimate assumes only recompute forward work is reduced.

The current fixed4 full recompute objective is `992.0002`. Peak70 objective is
`490.0003`.

```text
objective ratio = 490.0003 / 992.0002 = 0.49395
recompute objective reduction = 50.60%
```

Using the measured forward time `7.07s` as a rough proxy for one full forward
through all layers:

```text
saved_time = 7.07s * 50.60% = 3.58s
predicted_step_time = 66.40s - 3.58s = 62.82s
speedup = 66.40 / 62.82 = 1.057x
```

Projected metrics:

| Metric | Baseline | Peak70 conservative | Gain |
| --- | ---: | ---: | ---: |
| Step time | `66.40s` | `62.82s` | `-5.4%` |
| Tokens/s | `1110.4` | `1173.6` | `+5.7%` |
| TFLOPS | `179.5` | `189.7` | `+5.7%` |

Plain language: this is the cautious estimate. It only counts the forward
layers we believe are no longer recomputed.

### Peak70 Optimistic Estimate

This estimate assumes the backward/recompute-related part scales with the SCIP
objective.

Measured baseline:

```text
backward_time = 31.20s
other_time = 66.40s - 31.20s = 35.20s
```

Then:

```text
predicted_backward = 31.20s * 0.49395 = 15.41s
predicted_step_time = 35.20s + 15.41s = 50.61s
speedup = 66.40 / 50.61 = 1.312x
```

Projected metrics:

| Metric | Baseline | Peak70 optimistic | Gain |
| --- | ---: | ---: | ---: |
| Step time | `66.40s` | `50.61s` | `-23.8%` |
| Tokens/s | `1110.4` | `1456.7` | `+31.2%` |
| TFLOPS | `179.5` | `235.5` | `+31.2%` |

Plain language: this is optimistic because not all backward time is recompute.
Backward also includes autograd work, gradient movement, stream synchronization,
and optimizer-related effects.

### Why Not Claim 2x

If the whole step scaled by the objective ratio, peak70 would look like:

```text
speedup = 992.0002 / 490.0003 = 2.024x
tokens/s = 2248.0
TFLOPS = 363.4
```

This is not a realistic training prediction. The objective does not model the
entire step. It mainly models recompute. CPUAdam, parameter H2D movement,
gradient D2H movement, normal forward, loss, synchronization, and logging still
exist.

Plain language: the optimizer made the recompute part much cheaper, but the
whole training step has other bills to pay.

## Historical: Why CPU Offload Was Not Selected

The current model estimates one activation CPU offload round trip as:

```text
H2D + D2H ~= 125.83 ms
```

Under this cost model, recomputing a few layers is cheaper than copying an
activation to CPU and back. Therefore all solved schedules choose:

```text
num_cpu_offload_checkpoints = 0
```

Plain language: CPU offload is available in the model, but right now it looks
too slow to help. This could change if:

- recompute cost is measured higher,
- transfer bandwidth is better,
- transfer can be overlapped with compute,
- or memory pressure forces offload.

## Historical: Interpretation

Peak70 is the best current capped candidate:

- It keeps modeled peak under `70GB`.
- It adds `13` more GPU checkpoints than fixed4.
- It reduces current-style recompute objective by `50.6%`.
- It should improve end-to-end throughput, but likely by `5%` to `31%`, not by
  the full `2x` objective ratio.

Peak68 is safer:

- It keeps modeled peak under `68GB`.
- It has `27` checkpoints instead of `30`.
- Its objective is `532.0003`, worse than peak70 but still much better than
  fixed4 full recompute.

Old aggressive LAZY is not recommended as the next fair run:

- It has `39` checkpoints.
- It reached about `75.17GB` GPU peak.
- It leaves little room for allocator overhead and external processes.
- It already failed in the previous GPU2 experiment after another process used
  GPU memory.

## Historical: Current Limitations

1. The current solver optimizes activation placement only.
   It does not yet optimize parameter residency windows.

2. The objective uses a simple layer cost model.
   It is useful for scheduling decisions, but it is not a calibrated wall-clock
   simulator.

3. CPU offload is modeled but not selected.
   This is reasonable under current estimated bandwidth/cost, but should be
   revisited with measured overlap.

4. The current approach is offline.
   The schedule is generated before training and then executed. There is no
   online re-optimization based on live GPU memory, clock, or bandwidth yet.

5. The peak cap is modeled activation peak, not a perfect CUDA allocator bound.
   Real training may still need margin for fragmentation, temporary tensors,
   kernels, and other processes.

## Historical: Recommended Next Experiment

For a fair and safe next run:

1. Use the peak70 schedule only on a clean enough GPU with enough free memory.
2. Keep batch size `72`.
3. Keep the same MetaMathQA 70/30 split.
4. Keep DeepSpeed CPUAdam.
5. Log train loss, eval loss, eval ppl, EM, tokens/s, TFLOPS, step time, forward
   time, backward time, GPU peak, and CPU RSS.
6. If GPU memory is crowded, use peak68 first.

The key comparison should be:

```text
current GPU3 baseline:
  native checkpoint_interval=4, no LAZY schedule

vs.

LAZY peak70:
  schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak70.json
```

Success criteria:

- No OOM.
- GPU peak stays close to or below the intended cap.
- Tokens/s improves over the GPU3 baseline.
- TFLOPS improves over the GPU3 baseline.
- Eval/EM remains comparable to baseline.
