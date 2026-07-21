# LAZY-Train 建模与求解结果说明

日期：2026-07-08

设计草案：`docs/superpowers/specs/2026-07-08-lazy-train-design.md`

## 当前建模总览

这一版 LAZY-Train 是一个离线 PySCIPOpt 调度器。它把 activation checkpoint、GPU 显存、CPU offload、参数 H2D、梯度 D2H、activation H2D/D2H 放进同一个 PCIe 资源池里建模。

大白话：以前 optimizer 只知道 activation offload 会走 PCIe，但不知道参数和梯度也在抢同一条路。现在模型会先扣掉参数 H2D 和梯度 D2H 占用的 PCIe 容量，activation offload 只能用剩下的窗口容量。藏不住的通信才算 exposed communication。

未来 Muon 版本也应该沿用这个思路，而且要更进一步：

```text
Muon NS orthogonalization = 新的 GPU compute task
参数/梯度/momentum 搬运 = PCIe/NVLink communication task
目标 = 把通信藏进 GPU compute window，同时别让 NS 抢占关键 forward/backward 路径太多
```

大白话：Muon 不是简单把 CPUAdam 换个名字。它省 optimizer state，但新增了 GPU 矩阵计算；
这个计算和参数、梯度、momentum 的搬运必须一起调度，否则很容易变成“省了显存/内存，拖慢了 step”。

## 对比 Baseline 的核心创新

LazyTrain 相比 baseline 的核心创新，不只是“把 activation 放到 CPU”或者“多做几个
checkpoint”，而是把 **GPU 计算窗口** 和 **CPU-GPU 通信窗口** 放在同一个调度问题里优化。

大白话：baseline 更像是 GPU 算到哪里，需要什么就搬什么；如果数据还没搬完，GPU 就只能等。
LazyTrain 则提前问一个资源调度问题：

```text
GPU 正在算的时候，PCIe 能不能顺便把后面要用的数据搬好？
GPU 正在算的时候，PCIe 能不能顺便把暂时不用的数据搬回 CPU？
哪些通信能藏进计算时间里，哪些藏不住会让 GPU idle？
```

所以目标函数惩罚的不是全部通信，而是 **exposed communication**，也就是藏不进计算窗口、
会让 GPU 等 PCIe 的那部分通信。能和计算 overlap 的通信，在目标里基本不被当成额外 step
time。

这就是 LazyTrain 对比 baseline 的关键差异：

```text
Baseline: 显存不够就重算或被动搬数据，GPU 可能等通信。
LazyTrain: 预先规划 checkpoint、CPU offload、H2D/D2H，把通信尽量塞进 GPU compute window。
```

换句话说，LazyTrain 的优化目标不是单纯“省显存”，而是 **在显存受限时减少无效等待，让 GPU
尽量一直做有用计算**。

## 数学建模

### 集合与参数

```text
N = 64
K = 4
V = {0, 1, ..., N}
E = {(s, e) | 0 <= s < e <= N, e - s <= K}

A = activation_bytes
B_gpu = GPU activation budget
B_cpu = CPU activation budget，可选
R_{s,e} = block (s,e) 的 recompute cost

CapD_w = 第 w 个窗口的 D2H 总通信容量
CapH_w = 第 w 个窗口的 H2D 总通信容量
M^D_w = 第 w 个窗口 mandatory D2H bytes，当前是梯度 D2H
M^H_w = 第 w 个窗口 mandatory H2D bytes，当前是参数 H2D
BW_D = D2H 带宽
BW_H = H2D 带宽
epsilon = 很小的 checkpoint penalty
```

当前 Qwen3.6-27B 设置：

```text
A = 0.703125 GiB
estimated layer param = 0.615253 GiB
BW_D = 12 GB/s
BW_H = 12 GB/s
window_ms_scale = 5.0
capacity_fraction = 1.0
```

大白话：`CapD/CapH` 是某个 compute 窗口里 PCIe 能搬多少数据；`M^D/M^H` 是不管 LAZY 怎么调度都已经要占用的通信，比如梯度回 CPU、参数上 GPU。

### 决策变量

```text
x_{s,e} in {0,1},  for (s,e) in E
c_i     in {0,1},  for i in V
g_i     in {0,1},  for i in V
o_i     in {0,1},  for i in V

d_{i,w} >= 0
h_{i,w} >= 0
u_w     >= 0
v_w     >= 0
```

含义：

- `x_{s,e}=1`：选择 boundary `s` 到 `e` 作为一个 backward recompute block。
- `c_i=1`：boundary `i` 被保存成 checkpoint。
- `g_i=1`：boundary `i` 的 checkpoint 留在 GPU。
- `o_i=1`：boundary `i` 的 checkpoint offload 到 CPU。
- `d_{i,w}`：boundary `i` 的 activation D2H offload 有多少 bytes 安排在窗口 `w`。
- `h_{i,w}`：boundary `i` 的 activation H2D reload 有多少 bytes 安排在窗口 `w`。
- `u_w`：窗口 `w` 藏不住的 D2H exposed bytes。
- `v_w`：窗口 `w` 藏不住的 H2D exposed bytes。

## 约束

### 1. 路径约束

```text
sum_{e:(0,e) in E} x_{0,e} = 1
sum_{s:(s,0) in E} x_{s,0} = 0

sum_{s:(s,N) in E} x_{s,N} = 1
sum_{e:(N,e) in E} x_{N,e} = 0

sum_{s:(s,i) in E} x_{s,i} = c_i,  for 0 < i < N
sum_{e:(i,e) in E} x_{i,e} = c_i,  for 0 < i < N
```

大白话：schedule 必须从 boundary 0 连到 boundary 64，中间不能断，也不能分叉。

### 2. Checkpoint 类型约束

```text
c_i = g_i + o_i,  for i in V

g_0 = 1
g_N = 1
o_0 = 0
o_N = 0
```

大白话：每个 checkpoint 要么在 GPU，要么在 CPU。开头和结尾固定放 GPU。

### 3. GPU activation 显存硬约束

```text
A * sum_{i in V} g_i <= B_gpu
```

peak cap 换算：

```text
B_gpu =
    baseline_checkpoints * A
  + max(0, peak_cap_gb - baseline_peak_gb) * GiB
```

当前：

```text
peak70: B_gpu = 21.553125 GiB
peak68: B_gpu = 19.553125 GiB
```

### 4. CPU activation 内存约束

```text
A * sum_{i in V} o_i <= B_cpu
```

当前求解没有额外设置 CPU activation budget，所以这条没有成为瓶颈。

### 5. Activation offload/reload 完整性约束

如果 boundary `i` 被 offload 到 CPU，就必须安排完整的 D2H 和 H2D 通信量：

```text
sum_{w=i}^{N-1} d_{i,w} = A * o_i,  for 1 <= i < N
sum_{w=i}^{N-1} h_{i,w} = A * o_i,  for 1 <= i < N
```

### 6. 同一个 PCIe 资源池约束

```text
M^D_w + sum_{i=1}^{w} d_{i,w} <= CapD_w + u_w,  for 0 <= w < N
M^H_w + sum_{i=1}^{w} h_{i,w} <= CapH_w + v_w,  for 0 <= w < N
```

大白话：这一条就是“参数、梯度、activation 一起抢 PCIe”。如果参数 H2D 已经吃掉 H2D 窗口，activation reload 就只能等或产生 exposed H2D；如果梯度 D2H 已经吃掉 D2H 窗口，activation offload 也一样。

## 目标函数

```text
minimize
    sum_{(s,e) in E} R_{s,e} * x_{s,e}
  + incremental_exposed_D2H_time
  + incremental_exposed_H2D_time
  + epsilon * sum_i c_i
```

其中：

```text
incremental_exposed_D2H_time =
    (sum_w u_w - sum_w max(0, M^D_w - CapD_w)) / BW_D

incremental_exposed_H2D_time =
    (sum_w v_w - sum_w max(0, M^H_w - CapH_w)) / BW_H
```

为什么要减掉 mandatory baseline exposed？

因为参数 H2D 和梯度 D2H 是训练本来就有的通信。它们的 exposed time 对所有 activation schedule 基本是常数。优化器真正需要比较的是：某个 LAZY schedule 额外引入的 activation offload 是否导致更多 exposed communication。

大白话：baseline 本来就要交的“过路费”不该算成某个 activation schedule 的锅；只有 LAZY 多搬 activation 后额外造成的堵车，才算进目标函数。

## 当前求解结果

所有 schedule 都保持：

- batch size：`72`
- max sequence length：`1024`
- hidden size：`5120`
- layer 数：`64`
- H2D/D2H 带宽：`12 GB/s`
- layer recompute base cost：`20 ms`
- 新 PCIe pool 求解使用 `window_ms_scale=5.0`、`capacity_fraction=1.0`

### 主结果

| Schedule | 文件 | SCIP | peak | GPU ckpt | CPU offload | activation exposed | mandatory exposed | Objective |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed4 full recompute | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_fixed4_full_recompute.json` | `optimal` | N/A | `17` | `0` | N/A | N/A | `992.0002` |
| old peak70 fixed penalty | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak70.json` | `optimal` | `70GB` | `30` | `0` | N/A | N/A | `490.0003` |
| activation-only overlap peak70 | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak70_overlap_comm.json` | `timelimit` | `70GB` | `30` | `7` | `0.0ms` | N/A | `392.0004` |
| PCIe-pool peak70 | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak70_pcie_pool.json` | `timelimit` | `70GB` | `30` | `22` | `0.0ms` | `0.0ms` | `182.0005` |
| old peak68 fixed penalty | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak68.json` | `optimal` | `68GB` | `27` | `0` | N/A | N/A | `532.0003` |
| activation-only overlap peak68 | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak68_overlap_comm.json` | `optimal` | `68GB` | `27` | `7` | `0.0ms` | N/A | `434.0003` |
| PCIe-pool peak68 | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak68_pcie_pool.json` | `timelimit` | `68GB` | `27` | `22` | `0.0ms` | `0.0ms` | `224.0005` |
| PCIe-pool peak67 | `schedules/qwen3_6_27b_metamathqa_b72_pyscipopt_peak67_pcie_pool.json` | `timelimit` | `67GB` | `26` | `22` | `0.0ms` | `0.0ms` | `238.0005` |

注意：`PCIe-pool peak70/peak68` 都是 180 秒 time limit 下的可行解，还不是严格证明最优。

### PCIe pool 通信量

| Schedule | D2H capacity | mandatory D2H | activation D2H | H2D capacity | mandatory H2D | activation H2D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCIe-pool peak70 | `55.432GB` | `39.376GB` | `15.469GB` | `55.432GB` | `39.376GB` | `15.469GB` |
| PCIe-pool peak68 | `55.432GB` | `39.376GB` | `15.469GB` | `55.432GB` | `39.376GB` | `15.469GB` |
| PCIe-pool peak67 | `55.432GB` | `39.376GB` | `15.469GB` | `55.432GB` | `39.376GB` | `15.469GB` |

大白话：总窗口容量约 55.4GB；参数/梯度先吃掉约 39.4GB；剩下约 16.1GB，刚好能藏住 22 个 activation offload/reload 的 15.47GB，所以 activation exposed 还是 0。

### 为什么要看 no-mandatory 对照

同样 `window_ms_scale=5.0`、`capacity_fraction=1.0`，如果不把参数/梯度放进 PCIe pool：

| Schedule | GPU ckpt | CPU offload | Objective |
| --- | ---: | ---: | ---: |
| no-mandatory peak70 scale5 | `3` | `62` | `0.00065` |
| no-mandatory peak68 scale5 | `3` | `62` | `0.00065` |

这明显过于乐观：optimizer 会把几乎所有 activation 都 offload 到 CPU，因为它以为 PCIe 全空着。加入 mandatory 参数/梯度 traffic 后，CPU offload 从 `62` 降到 `22`，说明“抢 PCIe 车道”已经真正进入模型。

## 相比 baseline 的理论优化

当前 GPU3 baseline 对应 fixed4 full recompute，objective 是 `992.0002`。

| Schedule | Objective | 相对 full recompute 下降 |
| --- | ---: | ---: |
| old peak70 fixed penalty | `490.0003` | `50.60%` |
| activation-only overlap peak70 | `392.0004` | `60.48%` |
| PCIe-pool peak70 | `182.0005` | `81.65%` |
| old peak68 fixed penalty | `532.0003` | `46.37%` |
| activation-only overlap peak68 | `434.0003` | `56.25%` |
| PCIe-pool peak68 | `224.0005` | `77.42%` |

这里的 PCIe-pool objective 下降很大，主要来自更大的 overlap window 假设。它不能直接当真实吞吐提升，需要短程训练验证。

## 理论吞吐和 TFLOPS

当前 GPU3 baseline 最近 20 个 logged step：

```text
step_time = 66.40s
tokens/s  = 1110.4
TFLOPS    = 179.5
forward   = 7.07s
backward  = 31.20s
```

按 objective 对 backward/recompute 的影响做粗略外推：

| Schedule | 保守 tokens/s | 保守 TFLOPS | 乐观 tokens/s | 乐观 TFLOPS |
| --- | ---: | ---: | ---: | ---: |
| PCIe-pool peak70 | 约 `1216` | 约 `196.6` | 约 `1801` | 约 `291.2` |
| PCIe-pool peak68 | 约 `1210` | 约 `195.6` | 约 `1745` | 约 `282.1` |

保守估计只扣掉少重算的 forward proxy；乐观估计假设 backward/recompute 相关部分按 objective 比例下降。真实结果必须以训练日志为准。

## 当前限制

1. 参数 H2D 和梯度 D2H 已进入 PCIe 资源池，但还是按每层固定估算量建模，不是从真实 runtime trace 统计。
2. 每层参数量由 HF config 估算，未直接遍历真实 layer module。
3. 参数 H2D 在真实训练中可能发生 forward、recompute、backward 多次加载；当前用 multiplier 暴露接口，但默认只按 `1.0` 计。
4. 当前 runtime 里 activation offload 的实现仍需要进一步检查是否真正异步 overlap；建模结果不能直接等价于训练吞吐。
5. `window_ms_scale=5.0` 是根据实测 step 分解做的近似，需要 profiler 校准。

## 下一步建议

1. 加 profiler，记录参数 H2D、梯度 D2H、activation D2H/H2D 的真实 bytes 和 CUDA event 时间。
2. 用真实 trace 替换当前估算的 `M^D_w/M^H_w`。
3. 检查 `cpu_master.py` 里的 activation offload 是否非阻塞、是否用 pinned memory、是否真的能和 compute overlap。
4. 先跑短程 `PCIe-pool peak68`，看 GPU peak、tokens/s、TFLOPS、loss 是否正常。
5. 如果短程稳定，再跑 `PCIe-pool peak70`。
6. 把 Muon 作为未来 v4 候选，而不是直接替换 CPUAdam。Muon 的 Newton-Schulz orthogonalization
   是额外矩阵计算，CPU-native `CPUMuon` 大概率慢；更合理的是先调研 DeepSpeed-native
   Muon + ZeRO/offload，并在调度模型里显式考虑 Muon update 计算位置、momentum state
   residency、参数/梯度/动量的 GPU-CPU 通信 overlap。
