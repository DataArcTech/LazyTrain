# LAZY-Train Alpha+ PySCIPOpt 建模与求解说明

日期：2026-07-10

对应版本：`alpha+ hybrid8bit-fastclip`

相关文件：

- 配置：`examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit.yaml`
- 调度：`schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_pcie_pool.json`
- 求解脚本：`scripts/solve_lazy_train_schedule.py`
- 调度器核心：`infinity/scheduler/lazy_train.py`

## 建模总览

这一版 alpha+ 不是重新发明一个完全不同的 checkpoint schedule。它是在 alpha 的
PySCIPOpt activation 调度基础上，加了一层 optimizer-state 和 step-time 约束。

大白话：alpha 已经决定了哪些 activation 留 GPU、哪些 offload 到 CPU、哪些靠重算。alpha+
继续沿用这个显存/PCIe 调度框架，但把“能不能用一小部分 8-bit optimizer state，并且不要拖慢
step time”也放进求解流程里。

这里继承的 alpha 核心创新是 **计算和通信重叠调度**。也就是说，LazyTrain 不把 CPU-GPU
通信简单看成固定惩罚，而是判断参数 H2D、梯度 D2H、activation offload/reload 能不能放进
GPU compute window 里。只有藏不住、会让 GPU 等待的 exposed communication 才进入目标函数。

大白话：我们真正想减少的是 GPU 闲置。只要 PCIe 搬数据时 GPU 还在算，那这段通信就没有白白拖慢
step；如果 GPU 算完却在等数据，那才是 baseline 里最浪费的部分，也是 LazyTrain 调度要压下去的
部分。

当前实现是两阶段建模：

1. **Hybrid optimizer fraction 子问题**：用一个很小的 PySCIPOpt 模型选择 8-bit optimizer
   fraction `f`。
2. **Activation schedule 主问题**：用原来的 PySCIPOpt MILP 求 activation checkpoint、CPU
   offload、PCIe 资源池调度。

这意味着当前版本还不是一个完整的联合 MILP。optimizer fraction 会先被选出来，然后作为
metadata 和 CPU memory accounting 输入 activation schedule。

## 主要变量

### Activation 调度变量

```text
x_{s,e} in {0,1}
c_i     in {0,1}
g_i     in {0,1}
o_i     in {0,1}
d_{i,w} >= 0
h_{i,w} >= 0
u^D_w   >= 0
u^H_w   >= 0
```

含义：

- `x_{s,e}=1`：选择从 boundary `s` 到 boundary `e` 的一个 backward recompute block。
- `c_i=1`：boundary `i` 是一个 materialized checkpoint。
- `g_i=1`：checkpoint `i` 留在 GPU。
- `o_i=1`：checkpoint `i` offload 到 CPU。
- `d_{i,w}`：activation checkpoint `i` 的 D2H offload bytes 放在窗口 `w`。
- `h_{i,w}`：activation checkpoint `i` 的 H2D reload bytes 放在窗口 `w`。
- `u^D_w` / `u^H_w`：窗口 `w` 中藏不住的 D2H/H2D exposed bytes。

大白话：`x` 决定怎么切层，`g/o` 决定 activation 放哪儿，`d/h/u` 决定 PCIe 搬运是否会
挡住 GPU。

### Alpha+ optimizer 变量

```text
f in [0, f_max]
```

含义：

- `f`：建模上有多少比例的 trainable parameters 使用 CPU 8-bit AdamW optimizer state。
- `1-f`：剩余参数继续使用 DeepSpeed CPUAdam 快路径。

当前 alpha+ 使用：

```text
f_max = 0.02
```

注意：这是建模比例。真实 runtime 是按 tensor 粒度选择“大 tensor 优先”，所以 smoke
里配置 `0.02` 后实际选中了 `1` 个约 `1.27B` 参数的大 tensor，占真实 trainable
params `26.94B` 的约 `4.7%`。这是当前建模和 runtime 粒度之间的一个已知差异。

## 主要约束

### 1. 路径连通约束

```text
从 0 出发，最终到 N=64
中间 checkpoint 入度 = 出度 = c_i
每个 block 最多 max_segment_layers=4 层
```

大白话：schedule 必须是一条从第 0 个 boundary 走到第 64 个 boundary 的合法路径，不能断、
不能分叉，也不能一次重算太长。

### 2. Checkpoint 放置约束

```text
c_i = g_i + o_i
g_0 = 1
g_N = 1
o_0 = 0
o_N = 0
```

大白话：每个 checkpoint 要么在 GPU，要么在 CPU。开头和结尾固定留 GPU。

### 3. GPU peak 显存硬约束

```text
activation_bytes * sum_i g_i <= activation_budget_bytes
```

本次 Qwen3.6-27B / batch 72 / seq 1024 下：

```text
activation_bytes = 0.703125 GiB
peak_cap_gb = 70
baseline_peak_gb = 60.4
baseline_checkpoints = 17
activation_budget = 21.553125 GiB
```

求解结果里 GPU checkpoint 数是 `30`，所以 activation checkpoint 显存约：

```text
30 * 0.703125 GiB = 21.09375 GiB
```

它低于 `21.553125 GiB` 的 activation budget，因此 modeled peak 约等于 `70GB`。

### 4. CPU activation budget 约束

```text
activation_bytes * sum_i o_i <= cpu_activation_budget_bytes
```

alpha+ 当前 schedule metadata 中：

```text
cpu_memory_budget_gb = 0
cpu_activation_budget_gb = 0
```

也就是本次 alpha+ 没有启用 CPU 总内存硬约束；CPU 侧记录了 optimizer state 估算，但没有
让 CPU activation budget 成为 binding constraint。

大白话：这次 alpha+ 的主要公平目标是和 alpha 在同一个 peak70 activation schedule 下比速度，
不是用 8-bit optimizer 释放 CPU 内存后再重新扩大 CPU offload。

### 5. Activation offload/reload 完整性约束

```text
sum_w d_{i,w} = activation_bytes * o_i
sum_w h_{i,w} = activation_bytes * o_i
```

大白话：只要某个 checkpoint 被放到 CPU，就必须完整搬下去，也必须在 backward 需要时完整搬回来。

### 6. PCIe 资源池约束

```text
mandatory_D2H_w + sum_i d_{i,w} <= capacity_D2H_w + u^D_w
mandatory_H2D_w + sum_i h_{i,w} <= capacity_H2D_w + u^H_w
```

本次求解使用：

```text
activation_h2d_bandwidth_gbps = 12
activation_d2h_bandwidth_gbps = 12
activation_comm_capacity_fraction = 1.0
activation_comm_window_ms_scale = 5.0
include_param_grad_pcie = true
mandatory_D2H = gradient D2H
mandatory_H2D = parameter H2D
```

求解 metadata：

```text
D2H window capacity = 55.432 GiB
H2D window capacity = 55.432 GiB
mandatory D2H      = 39.376 GiB
mandatory H2D      = 39.376 GiB
exposed activation communication = 0.0 ms
mandatory exposed communication  = 0.0 ms
```

大白话：参数上 GPU、梯度回 CPU 已经先占掉一部分 PCIe 窗口，activation offload/reload 只能用
剩下的空档。当前解里 22 个 activation offload 仍然能藏进空档，没有额外暴露通信时间。

### 7. Hybrid 8-bit step-time 约束

Alpha+ 新增的 optimizer 子问题是：

```text
maximize f

subject to:
  0 <= f <= f_max
  T_alpha - Delta_clip + C_full8 * f <= T_alpha
```

其中：

```text
T_alpha    = 119.18 s
Delta_clip = 18.0 s
C_full8    = 123.0 s
f_max      = 0.02
```

无 `f_max` 时，step-time 约束允许：

```text
f <= Delta_clip / C_full8 = 18 / 123 = 0.1463
```

但之前尝试 `14.6%` hybrid 8-bit 时，实测 step time 和瞬时 CPU RSS 都不理想，所以当前把
`f_max` 硬收紧到 `0.02`。

最终求解：

```text
selected f = 0.02
estimated_step = 119.18 - 18 + 123 * 0.02 = 103.64 s
```

大白话：fast grad clip 省出来约 18 秒，我们只允许 8-bit optimizer 花掉其中很小一部分，
避免 full CPU 8-bit 那种 optimizer step 变成大瓶颈。

## 目标函数

### Activation schedule 目标

```text
minimize
  recompute_cost
+ incremental_exposed_D2H_time
+ incremental_exposed_H2D_time
+ checkpoint_penalty * num_checkpoints
```

其中：

```text
incremental_exposed_time =
  当前 schedule 暴露通信时间 - mandatory traffic 本来就会暴露的通信时间
```

大白话：参数 H2D 和梯度 D2H 是训练本来就要付的通信成本，不能全算到 activation schedule
头上。目标函数只惩罚 LAZY 多搬 activation 之后额外造成的 PCIe 堵车。

### Hybrid optimizer 子目标

```text
maximize f
```

大白话：在不超过 alpha step-time 预算的前提下，尽量多用一点 8-bit optimizer state。
当前因为 `f_max=0.02`，求解器会直接选到 `0.02`。

## 求解结果

### Alpha 与 alpha+ 对比

| 项目 | Alpha peak70 | Alpha+ hybrid8bit-fastclip |
|:-----|:-------------|:---------------------------|
| Schedule file | `qwen3_6_27b_metamathqa_b72_lazy_peak70_pcie_pool.json` | `qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_pcie_pool.json` |
| SCIP status | `timelimit` | `timelimit` |
| Optimizer | DeepSpeed CPUAdam | DeepSpeed CPUAdam + small CPU AdamW 8-bit slice |
| Fast grad clip | 默认关闭 | 开启 |
| Objective | `182.00052` | `182.00052` |
| Checkpoints | `52` | `52` |
| GPU checkpoints | `30` | `30` |
| CPU offload checkpoints | `22` | `22` |
| Modeled peak cap | `70GB` | `70GB` |
| Exposed activation comm | `0.0ms` | `0.0ms` |
| Optimizer state mode | 未记录，运行时为 CPUAdam | `hybrid_8bit_adam` |
| Modeled 8-bit fraction | `0` | `0.02` |
| Estimated optimizer state | 未记录 | `173.80 GiB` |
| Estimated hybrid step | 不适用 | `103.64s` |

结论：alpha+ 没有改变 activation checkpoint 的最优路径；它继承 alpha 的 peak70
activation/PCIe 调度，然后在 optimizer 和 grad clip 阶段做增量优化。

注意：`timelimit` 表示 SCIP 在时间限制内找到了可行解，但没有证明全局最优。这里的对比用于
实验版本复现和工程决策，不应写成“严格数学最优”。

### 与 full 8-bit memory-study 对比

| 项目 | Full CPU 8-bit | Alpha+ hybrid8bit-fastclip |
|:-----|:---------------|:---------------------------|
| Optimizer state mode | `8bit_adam` | `hybrid_8bit_adam` |
| Modeled 8-bit fraction | `1.0` | `0.02` |
| Estimated optimizer state | `44.16 GiB` | `173.80 GiB` |
| Derived CPU activation budget | `91.62 GiB` | 未启用 |
| Objective | `182.00052` | `182.00052` |
| GPU/CPU checkpoint count | `30 / 22` | `30 / 22` |
| 用途 | 内存研究、正确性 smoke | 当前速度实验版本 |

大白话：full 8-bit 非常省 optimizer state，但 CPU optimizer step 太慢；alpha+ 少省一点内存，
但保留 DeepSpeed CPUAdam 快路径，所以更适合当前全量训练实验。

## 相比 alpha 优化了什么

### 1. 没有重新优化 activation schedule

Alpha 已经把 fixed4 full recompute 的 objective 从 `992.0002` 降到 peak70 PCIe-pool
的 `182.0005`，主要来自：

- 更多 GPU checkpoint：`17` 增加到 `30`。
- CPU offload checkpoint：`0` 增加到 `22`。
- 参数 H2D、梯度 D2H、activation H2D/D2H 进入同一个 PCIe 资源池。
- zero-waste recompute 跳过 block tail 上无用的重算。

Alpha+ 仍然使用同一个 activation 调度结构。

### 2. 新增 optimizer-state 压缩建模

Alpha 只关心 activation 和 PCIe。Alpha+ 额外记录：

```text
optimizer_state_mode = hybrid_8bit_adam
optimizer_8bit_fraction = 0.02
estimated_optimizer_state = 173.80 GiB
```

大白话：现在求解结果知道 optimizer state 是什么模式，而不是只管 activation。

### 3. 新增 step-time 预算约束

Alpha+ 不盲目追求更大 8-bit fraction，而是要求：

```text
hybrid estimated step <= alpha measured step
```

所以当前选 `2%` 是保守的工程点，不是理论上 8-bit 只能做 2%。

### 4. 把 fast grad clip 作为 alpha+ 的一部分

Fast grad clip 不是 PySCIPOpt activation MILP 的变量，但它进入了 hybrid fraction
子问题的时间预算：

```text
T_alpha - Delta_clip + C_full8 * f
```

这解释了为什么 alpha+ 的 8-bit 比例很小，但 smoke step time 仍然比 alpha 好：
主要时间收益来自 fast grad clip，8-bit slice 主要贡献是小幅降低 CPU optimizer-state
内存压力，并验证 8-bit optimizer 路径。

## 实测 smoke 结果

| 指标 | Alpha | Alpha+ hybrid8bit-fastclip |
|:-----|------:|---------------------------:|
| Step time | `119.18s` | `98.70s` |
| TFLOPS | `100.0` | `120.7` |
| Tokens/s | `618.6` | `747.0` |
| CPU RSS | `361.41GB` | `354.33GB` |
| GPU peak | `68.84GB` | `68.84GB` |

Alpha+ phase breakdown：

| Phase | Time |
|:------|-----:|
| Forward | `12.97s` |
| Backward | `27.13s` |
| Grad clip | `15.46s` |
| Optimizer step | `38.80s` |
| Param sync | `1.26s` |
| Zero grad | `3.08s` |

大白话：alpha+ 的主要实测收益是 CPU 后处理阶段更快。GPU forward/backward schedule 仍然是
alpha peak70 那套。

## 复现求解命令

```bash
cd /data2/dataarc/wuxiaojun/RL/LazyTrain

.venv/bin/python3 scripts/solve_lazy_train_schedule.py \
  --model /data1/dataarc/models/Qwen3.6-27B \
  --output schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_pcie_pool.json \
  --batch-size 72 \
  --max-seq-len 1024 \
  --dtype-bytes 2 \
  --peak-cap-gb 70 \
  --baseline-peak-gb 60.4 \
  --baseline-checkpoint-interval 4 \
  --max-segment-layers 4 \
  --layer-recompute-ms 20 \
  --enable-overlap-aware-offload \
  --activation-comm-capacity-fraction 1.0 \
  --activation-comm-window-ms-scale 5.0 \
  --activation-h2d-bandwidth-gbps 12 \
  --activation-d2h-bandwidth-gbps 12 \
  --include-param-grad-pcie \
  --optimizer-state-mode hybrid_8bit_adam \
  --optimizer-max-8bit-fraction 0.02 \
  --optimizer-alpha-step-sec 119.18 \
  --optimizer-fast-grad-clip-saving-sec 18 \
  --optimizer-full-8bit-extra-step-sec 123 \
  --checkpoint-penalty 1e-5 \
  --time-limit-sec 180 \
  --trust-remote-code
```

## 当前局限

1. 当前 alpha+ 是两阶段优化，不是 activation schedule 和 optimizer fraction 的完整联合 MILP。
2. `f=0.02` 是建模比例，runtime 按 tensor 粒度选择，实际覆盖比例可能更高。
3. CPU memory budget 在 alpha+ schedule 中没有启用，所以 optimizer-state 压缩还没有反过来改变
   activation offload 数量。
4. `C_full8=123s` 和 `Delta_clip=18s` 来自 smoke 经验，需要更多 step 的 profiler 校准。
5. PCIe mandatory traffic 仍按 layer 参数量估算，后续应该用真实 trace 替换。

## 下一步

1. 做 `0%, 1%, 2%, 4%, 8%` hybrid fraction sweep，记录 step time、CPU RSS、
   optimizer phase breakdown。
2. 把 runtime 的 tensor 粒度选择结果回写到 metadata，让文档里的 modeled fraction 和 actual
   fraction 同时可见。
3. 启用 CPU total memory budget 后，观察 8-bit optimizer state 是否能换来更多 CPU activation
   offload 或更大的 batch size。
4. 把 fast grad clip 做 ablation：`alpha`、`alpha + fast_clip`、`hybrid + stable_clip`、
   `hybrid + fast_clip` 四组分开测。
