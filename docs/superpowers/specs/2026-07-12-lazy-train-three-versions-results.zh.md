# LAZY-Train 三版本实验记录：baseline / alpha / 8bit

日期：2026-07-12

本文记录当前 Qwen3.6-27B / MetaMathQA / batch size 72 的三个版本表现：

1. `baseline`：MegaTrain-compatible 固定 checkpoint baseline。
2. `alpha`：LAZY-Train peak70 PySCIPOpt activation schedule。
3. `8bit`：LAZY-Train peak70 + `hybrid_adamw_8bit` + fast grad clip。

这里的 `8bit` 不是默认使用全量 CPU 8-bit AdamW。当前表现最好的版本是 hybrid 方案：
绝大多数参数继续走 DeepSpeed CPUAdam 快路径，只给一小部分参数使用 CPU 8-bit AdamW state，
同时打开 fast grad clip。

## 共同实验设置

| 项目 | 设置 |
|:-----|:-----|
| 模型 | `/data1/dataarc/models/Qwen3.6-27B` |
| dtype | BF16 |
| attention | `sdpa` |
| 数据集 | ModelScope MetaMathQA，70% train / 30% test |
| Train size | `276499` |
| Test size | `118501` |
| Batch size | `72` |
| Max seq len | `1024` |
| Epoch steps | `3841` |
| Eval | test split sampled eval，`sample_size=10000`，约每 `0.1` epoch |
| W&B project | `LazyTrain` |

大白话：三个版本都在同一个 27B 模型、同一份 MetaMathQA 70/30 数据、同一个 batch size 72
上比较。这样吞吐、TFLOPS、loss 的差别主要来自训练 runtime 和调度方案，而不是数据或 batch
不一致。

## 三个版本分别是什么

| Version | 配置 | 启动脚本 | 核心区别 |
|:--------|:-----|:---------|:---------|
| `baseline` | `examples/sft/configs/qwen3_6_27b_metamathqa_b72_baseline.yaml` | `scripts/run_qwen3_6_27b_metamathqa_b72_baseline_tmux.sh` | 固定 `checkpoint_interval=4`，DeepSpeed CPUAdam，不使用 LAZY schedule |
| `alpha` | `examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70.yaml` | `scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_tmux.sh` | PySCIPOpt 选择 activation checkpoint / CPU offload / recompute，显存 cap 约 70GB |
| `8bit` | `examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit.yaml` | `scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_tmux.sh` | alpha schedule + `hybrid_adamw_8bit`，`eight_bit_fraction=0.02`，`fast_grad_clip=true` |

大白话：

- `baseline` 是 MegaTrain 原来的“每隔几层存一个 activation，不够就重算”的路线。
- `alpha` 是 LAZY-Train 的核心版本：把显存、CPU 内存、PCIe 通信和重算变成调度问题，让更多
  有价值的 activation 留在 GPU，部分 activation offload 到 CPU，并尽量把通信藏进 GPU 计算窗口。
- `8bit` 是当前 alpha+ 版本：沿用 alpha 的调度，再优化 optimizer / grad clipping 这部分耗时。

## 当前结果总表

| Version | Run status | Train steps | Peak GPU | Peak CPU | Avg step latency | Avg TFLOPS | Last-100 tokens/s | Last-100 TFLOPS | Final / latest eval loss |
|:--------|:-----------|------------:|---------:|---------:|-----------------:|-----------:|------------------:|----------------:|-------------------------:|
| `baseline` | complete | `3841/3841` | `60.40GB` | `339.99GB` | `67.451s` | `176.9` | `1075.8` | `173.9` | `0.2854` |
| `alpha` | partial | `1044/3841` | `68.84GB` | `362.01GB` | `61.750s` | `193.2` | `1197.9` | `193.6` | `0.1260` at step 768 |
| `8bit` | complete | `3841/3841` | `68.84GB` | `360.23GB` | `54.374s` | `219.3` | `1331.8` | `215.3` | `0.1187` |

说明：

- `Avg step latency` 和 `Avg TFLOPS` 来自完整 full-step train records；baseline 和 8bit 与日志里的
  W&B summary 一致。
- `Last-100 tokens/s` 只取最后 100 个完整 batch 的 train step，避开最后一个 partial batch 和 eval。
- `alpha` 目前只有 partial run，所以它的 loss 不能直接和完整训练后的 baseline / 8bit 当最终效果比较；
  但吞吐和资源占用已经能反映调度带来的 step-time 变化。

## 相对 baseline 的提升

| Version | Avg TFLOPS speedup | Last-100 tokens/s speedup | Step latency reduction |
|:--------|-------------------:|--------------------------:|-----------------------:|
| `alpha` | `+9.2%` | `+11.4%` | `-8.4%` |
| `8bit` | `+24.0%` | `+23.8%` | `-19.4%` |

大白话：alpha 证明 LAZY 的显存/PCIe/重算调度有收益；8bit 版本在 alpha 的基础上进一步把
optimizer 和 grad clipping 的尾巴压下去，所以完整跑下来比 baseline 快了一截。

## 资源调度结果

alpha 和 8bit 使用同一类 peak70 activation schedule：

| 项目 | 值 |
|:-----|:---|
| Layers | `64` |
| Checkpoints | `52` |
| GPU checkpoints | `30` |
| CPU-offloaded checkpoints | `22` |
| Per-checkpoint activation | `0.703125 GiB` |
| Activation GPU budget | `21.553125 GiB` |
| Modeled GPU checkpoint memory | `30 * 0.703125 = 21.09375 GiB` |
| Peak cap | `70GB` |
| Baseline peak reference | `60.4GB` |
| PCIe bandwidth used by model | `12 GB/s` H2D and D2H |
| Exposed activation communication | `0.0 ms` in solver metadata |

大白话：H100 80GB 不应该只保守地用到 60GB。alpha/8bit 把显存 cap 提到约 70GB，多留一些
activation，少做一些 backward recompute。CPU offload 的 activation 不是随便搬，而是尽量安排在
GPU 还在算的时候搬，目标是减少 GPU 等数据的空等时间。

## 8bit 版本的准确含义

当前默认推荐的 `8bit` 版本是：

```yaml
optimizer:
  type: "hybrid_adamw_8bit"
  eight_bit_fraction: 0.02
  fast_grad_clip: true
```

它不是全量 8-bit optimizer。全量 CPU 8-bit AdamW 主要是 memory-compression path，目前仍然偏慢，
所以 runner 里保留了防误跑保护。当前 `8bit` 结果更准确地说是：

```text
LAZY peak70 schedule + small hybrid 8-bit optimizer-state slice + fast grad clip
```

大白话：这个版本的收益不全来自“2% 参数变 8bit”。它还包括 fast grad clip 和 optimizer 路径优化。
所以论文/报告里应该称为 `8bit/hybrid optimizer alpha+`，不要写成“全量 8-bit AdamW 比 baseline 快”。

## 指标来源

| Version | Metrics source | Log source | W&B |
|:--------|:---------------|:-----------|:----|
| `baseline` | `/data2/dataarc/wuxiaojun/RL/MegaTrain/metrics/qwen3_6_27b_metamathqa_70_30_cpuadam_train_20260707_203927.jsonl` | `/data2/dataarc/wuxiaojun/RL/MegaTrain/logs/qwen3_6_27b_metamathqa_full_20260707_203927.log` | `https://wandb.ai/wuxiaojun/LazyTrain/runs/6bt2gqbz` |
| `alpha` | `/data2/dataarc/wuxiaojun/RL/MegaTrain/metrics/qwen3_6_27b_metamathqa_70_30_cpuadam_lazy_peak70_pcie_pool_async_metrics.jsonl` | `/data2/dataarc/wuxiaojun/RL/MegaTrain/logs/qwen3_6_27b_metamathqa_lazy_peak70_pcie_pool_async_evalchunk64_20260708_2334.log` | `https://wandb.ai/wuxiaojun/LazyTrain/runs/0u715uny` |
| `8bit` | `/data2/dataarc/wuxiaojun/RL/LazyTrain/metrics/qwen3_6_27b_metamathqa_lazy_peak70_hybrid8bit_b72_gpu2_20260710_alpha_plus_hybrid8bit_fastclip_gpu2.jsonl` | `/data2/dataarc/wuxiaojun/RL/LazyTrain/logs/qwen3_6_27b_metamathqa_lazy_peak70_hybrid8bit_b72_gpu2_20260710_alpha_plus_hybrid8bit_fastclip_gpu2.log` | `https://wandb.ai/wuxiaojun/LazyTrain/runs/i2q09qnc` |

注意：baseline 和 alpha 的历史结果来自迁移到 LazyTrain 仓库前的 MegaTrain 目录；当前可复跑脚本已经在
LazyTrain 仓库里。以后新增实验应该统一写到 `/data2/dataarc/wuxiaojun/RL/LazyTrain`。

## 目前还缺什么

1. `alpha` 需要在 LazyTrain 仓库重新跑完整 `3841` steps，才能和 baseline / 8bit 做最终 loss 对齐。
2. EM 还没有形成三版本完整表。baseline 历史 run 训练后曾尝试跑 EM，但因为数据目录迁移，
   脚本找不到旧 MegaTrain test path 而失败。当前已经有 LazyTrain 下的 test split 和 8bit final model，
   后续可以统一重跑生成式 EM。
3. 当前表格重点记录 runtime 指标和 eval loss / ppl；论文报告里的最终 EM 需要单独补齐。

## 未来 v4：Muon-offload 方向

第四个版本先放入未来计划，不进入当前实现。Muon 的吸引力在于 optimizer state 比 Adam 系列少：
AdamW 需要一阶矩和二阶矩两个状态，Muon 对适合的 hidden matrix 参数主要维护 momentum buffer。
但 Muon 的 Newton-Schulz orthogonalization 很吃矩阵计算，本质上是用额外计算换 optimizer-state
显存/内存。对 LazyTrain 当前 CPU-master 路线来说，如果照着 CPUAdam 做一个 CPU-native
`CPUMuon`，大概率会很慢，因为最重的 orthogonalization 会落到 CPU 上。

这一版如果以后做，开头就应该按下面这个资源调度问题来定义：

```text
Muon NS orthogonalization = 新的 GPU compute task
参数/梯度/momentum 搬运 = PCIe/NVLink communication task
目标 = 把通信藏进 GPU compute window，同时别让 NS 抢占关键 forward/backward 路径太多
```

更合理的未来路线是 `muon-offload`：

```text
DeepSpeed-native Muon + ZeRO/offload smoke
先验证 DeepSpeed 自己的 GPU/ZeRO 路径能否跑通，再决定是否值得接入 LazyTrain 调度器。
```

大白话：Muon 不是 CPUAdam 的简单替代品。CPUAdam 是在 CPU 上高效做 Adam 更新；Muon 则需要
把矩阵 update 做正交化，最好让 GPU 或 DeepSpeed ZeRO 内部机制处理。若未来要把 Muon 变成
LazyTrain 的正式版本，需要更精细地控制 GPU-CPU 通信：哪些参数/梯度/动量留 GPU，哪些 offload
到 CPU，Newton-Schulz 计算什么时候做，怎样和 layer streaming、activation offload、参数 H2D
overlap。否则可能省了一部分 CPU/GPU state，却把 step time 花在 CPU 矩阵计算或额外搬运上。

## 当前结论

在当前已有结果里，`8bit` 是最好的完整版本：平均 `219.3 TFLOPS`，比 baseline 的
`176.9 TFLOPS` 高约 `24.0%`，完整训练后 test eval loss 为 `0.1187`。`alpha` partial run
已经显示调度本身能把平均 TFLOPS 从 `176.9` 提到约 `193.2`，但它还不是完整最终结果。
