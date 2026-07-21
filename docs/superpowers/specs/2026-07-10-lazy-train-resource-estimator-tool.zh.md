# LAZY-Train 资源估算工具说明

日期：2026-07-10

工具：`scripts/estimate_lazy_train_plan.py`

## 这个工具做什么

这个工具用一个 HuggingFace model config、GPU 显存、CPU 内存上限、PCIe 通信速度，快速估算
LazyTrain 在该资源条件下的调度结果。

大白话：给它一个模型结构和机器资源，它会先读 HF config，估算层数、hidden size、每层参数量、
activation 大小，然后调用当前 PySCIPOpt 调度器，回答几个问题：

- 当前 batch size 能不能跑？
- 如果 GPU activation budget 不够，batch size 要降到多少？
- 如果 CPU 参数、梯度、optimizer state 本身放不下，是否需要加 CPU 内存或换 optimizer state？
- 预计会放多少 GPU checkpoint、多少 CPU offload checkpoint？
- 参数 H2D、梯度 D2H、activation offload/reload 在 PCIe 资源池里是否会产生 exposed communication？

它是 **训练前估算器**，不是完整 profiler。真实训练仍要看 runtime 日志里的 GPU peak、CPU RSS、
tokens/s、TFLOPS 和 loss。

## 默认值

默认值按当前正在跑的 Qwen3.6-27B alpha+ 实验设置：

| 参数 | 默认值 | 来源 |
|:-----|------:|:-----|
| `--batch-size` | `32` | 工具默认探索 batch 32 |
| `--max-seq-len` | `1024` | 当前 SFT 实验 |
| `--gpu-memory-gb` | `80` | H100/H800 80GB 级别 |
| `--peak-cap-gb` | `70` | 当前 peak70 调度 |
| `--cpu-memory-budget-gb` | `360` | 当前 alpha+ 实测 CPU RSS 约 `354.54GB`，向上取整 |
| `--h2d-bandwidth-gbps` | `12` | 当前 PCIe 建模默认 |
| `--d2h-bandwidth-gbps` | `12` | 当前 PCIe 建模默认 |
| `--activation-comm-window-ms-scale` | `5.0` | 当前 peak70 PCIe-pool 调度 |
| `--activation-comm-capacity-fraction` | `1.0` | 当前 peak70 PCIe-pool 调度 |
| `--optimizer-state-mode` | `hybrid_8bit_adam` | alpha+ 默认 |
| `--optimizer-8bit-fraction` | `0.02` | alpha+ 默认 |
| `--gpu-runtime-overhead-gb` | `40` | 用于保守吸收 CUDA allocator、workspace、runtime buffer 等固定开销 |

大白话：默认值是“当前实验机器和 alpha+ 策略”的保守估算，不是所有模型的最优参数。

## 输入与输出

最小命令：

```bash
cd /data2/dataarc/wuxiaojun/RL/LazyTrain

.venv/bin/python3 scripts/estimate_lazy_train_plan.py \
  --model /path/to/hf/model-or-config-dir
```

常用参数：

```bash
--gpu-memory-gb 80
--peak-cap-gb 70
--cpu-memory-budget-gb 360
--h2d-bandwidth-gbps 12
--d2h-bandwidth-gbps 12
--batch-size 32
--min-batch-size 1
--max-seq-len 1024
--time-limit-sec 30
--format json        # json 或 markdown
```

输出中最重要的字段：

| 字段 | 含义 |
|:-----|:-----|
| `feasible` | 当前资源下是否找到可行 schedule |
| `batch_size` | 选中的 batch size；如果自动降 batch，会小于输入 |
| `reason` | `ok`、`cpu_base_exceeds_budget`、`gpu_activation_budget_too_small` 等 |
| `static_gpu_gb` | 不随 checkpoint 数变化的 GPU 固定占用估算 |
| `activation_bytes_per_checkpoint_gb` | 一个 activation checkpoint 的显存 |
| `activation_budget_gb` | peak cap 下留给 activation checkpoints 的显存 |
| `cpu_base_gb` | CPU 参数、梯度、optimizer state、额外开销的总估算 |
| `cpu_activation_budget_gb` | CPU base 之外还能放 activation offload 的空间 |
| `num_gpu_checkpoints` | 留在 GPU 的 checkpoint 数 |
| `num_cpu_offload_checkpoints` | offload 到 CPU 的 checkpoint 数 |
| `exposed_activation_comm_ms` | activation 通信藏不进计算窗口导致的额外时间 |
| `mandatory_exposed_comm_ms` | 参数/梯度 mandatory traffic 本身暴露出来的通信时间 |

## 自动降低 batch size

工具默认从 `--batch-size` 开始尝试。如果 GPU activation budget 不够，会一路往下尝试：

```text
32 -> 31 -> 30 -> ... -> 1
```

直到找到可行 batch size 或降到 1 仍不可行。

但是有一类情况降 batch 没用：

```text
CPU 参数 + CPU 梯度 + optimizer state + CPU overhead > CPU memory budget
```

这部分和 batch size 基本无关。比如 120B 模型用 BF16 全参训练时，CPU 参数、梯度和 Adam
状态本身就可能超过默认 `360GB`，这时工具会返回：

```text
reason = cpu_base_exceeds_budget
suggestion = increase_cpu_memory_or_reduce_optimizer_state
```

大白话：activation 太大可以降 batch；模型本体和 optimizer state 太大，降 batch 也救不了。

## Qwen3.5/Qwen3.6 27B 示例

如果网络可访问 HuggingFace，可以直接用 Qwen3.5-27B：

```bash
.venv/bin/python3 scripts/estimate_lazy_train_plan.py \
  --model Qwen/Qwen3.5-27B \
  --batch-size 32 \
  --max-seq-len 1024 \
  --trust-remote-code \
  --format markdown
```

当前机器上可直接使用本地 Qwen3.6-27B 路径：

```bash
.venv/bin/python3 scripts/estimate_lazy_train_plan.py \
  --model /data1/dataarc/models/Qwen3.6-27B \
  --batch-size 32 \
  --max-seq-len 1024 \
  --trust-remote-code \
  --format json
```

本地 Qwen3.6-27B / batch 32 / 默认资源的实测估算结果：

```text
feasible = true
selected batch size = 32
estimated params = 23.68B
static GPU = 48.43 GiB
activation per checkpoint = 0.3125 GiB
activation budget = 21.57 GiB
CPU base = 294.03 GiB
CPU activation budget = 65.97 GiB
GPU checkpoints = 65
CPU offload checkpoints = 0
exposed activation communication = 0.0 ms
SCIP status = optimal
```

为什么 batch 32 时 CPU offload 是 0？

因为每个 activation checkpoint 只有 `0.3125GiB`，70GB cap 下已经能把所有 65 个 boundary
checkpoint 放到 GPU，不需要 offload。

如果想模拟当前正在跑的 batch 72 实验：

```bash
.venv/bin/python3 scripts/estimate_lazy_train_plan.py \
  --model /data1/dataarc/models/Qwen3.6-27B \
  --batch-size 72 \
  --max-seq-len 1024 \
  --trust-remote-code \
  --time-limit-sec 30 \
  --format json
```

注意：这个工具用 config 估算固定 GPU 占用，正式 alpha schedule 用 GPU3 baseline peak
`60.4GB` 做过实测校准。因此工具结果和正式 schedule 会接近，但不会逐字段完全一致。

## GPT-OSS-120B 示例

下载 config 的命令：

```bash
mkdir -p examples/hf_configs/gpt-oss-120b
.venv/bin/hf download hf://openai/gpt-oss-120b/config.json \
  --local-dir examples/hf_configs/gpt-oss-120b
```

如果直连 HuggingFace 不通，可以用 mirror：

```bash
HF_ENDPOINT=https://hf-mirror.com \
.venv/bin/hf download openai/gpt-oss-120b config.json \
  --local-dir examples/hf_configs/gpt-oss-120b
```

本次开发时，直连 HuggingFace 返回 `Network is unreachable`，mirror 下载也读超时。为了让示例可运行，
仓库里已经放了一份公开 config：

```text
examples/hf_configs/gpt-oss-120b/config.json
```

默认资源估算：

```bash
.venv/bin/python3 scripts/estimate_lazy_train_plan.py \
  --model examples/hf_configs/gpt-oss-120b \
  --batch-size 32 \
  --max-seq-len 1024 \
  --format json
```

结果：

```text
feasible = false
reason = cpu_base_exceeds_budget
estimated params = 116.54B
CPU base = 1321.38 GiB
CPU memory budget = 360GB
CPU shortfall = 961.38 GiB
```

大白话：默认 `360GB` CPU 内存不够。这里不是 batch size 太大，而是 120B BF16 全参训练的
参数、梯度和 hybrid Adam state 本身就太大。

如果给足 CPU 内存，再用较低的 GPU runtime overhead 做探索：

```bash
.venv/bin/python3 scripts/estimate_lazy_train_plan.py \
  --model examples/hf_configs/gpt-oss-120b \
  --batch-size 32 \
  --max-seq-len 1024 \
  --cpu-memory-budget-gb 1600 \
  --gpu-runtime-overhead-gb 12 \
  --format json
```

得到的估算：

```text
feasible = true
selected batch size = 32
estimated params = 116.54B
static GPU = 49.98 GiB
activation per checkpoint = 0.1758 GiB
activation budget = 20.02 GiB
CPU base = 1321.38 GiB
CPU activation budget = 278.62 GiB
GPU checkpoints = 37
CPU offload checkpoints = 0
mandatory exposed communication = 31259.54 ms
```

这个结果说明两件事：

1. CPU 内存是 120B 的第一道硬门槛。
2. 即使 GPU activation 能放下，参数/梯度 mandatory PCIe traffic 也非常大，通信会成为主要瓶颈。

## 当前估算局限

1. 参数量来自 HF config 公式估算，不会加载真实权重。
2. MoE 模型按所有 local experts 计入 optimizer state，因为全参训练需要为所有 expert 参数维护状态。
3. `gpu_runtime_overhead_gb` 是保守固定项，真实值需要用 runtime 日志校准。
4. 工具输出的是训练前调度估计，不保证真实 tokens/s。
5. 对新模型，建议先跑 estimator，再跑 1-step smoke，最后再开 full run。

## 未来改进：MoE-aware expert-level scheduling

MegaTrain 目前对 MoE 的支持是 layer-level 的：调度器看到的是一个完整的 Transformer layer，
参数搬运也是按整层进行；MoE router、top-k expert 选择和 expert dispatch 都发生在 HuggingFace
layer 的 `forward()` 内部。也就是说，MegaTrain 能执行 MoE，是因为 HF MoE layer 本身会做
稀疏 expert 计算，但 MegaTrain 当前并没有利用“一个 batch 只激活少数 experts”来减少
CPU->GPU 参数传输。

大白话：当前系统看到的是“这一层很大”，还不是“这一层里有很多 expert，本 batch 只用了其中一部分”。
因此现在的 estimator 对 MoE 采用全量参数估算 CPU memory、optimizer state 和 mandatory PCIe
traffic，是保守但符合当前 runtime 的。后续真正的 MoE 优化方向是把调度粒度从 layer 细化到
expert，例如 hot experts 常驻 GPU、active experts 提前预取、低频 experts 留在 CPU，并把
router 统计、expert 命中率和 expert 参数 H2D 放进同一个资源调度模型里。
