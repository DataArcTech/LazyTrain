# 朴素全量 AdamW 混合精度训练显存估算

日期：2026-07-08

## 一句话结论

如果是最朴素的 full fine-tuning，并且每张 GPU 都保存完整模型状态，那么 AdamW 混合精度训练经常用：

```text
模型状态显存 ~= N * 18 bytes
```

这里 `N` 是参数个数，不是模型文件大小。比如 `27B` 模型，`N=27e9`。

大白话：`N*18` 不是 activation，也不是 batch size 相关的部分；它主要是在算“训练一个参数时，除了半精度权重本身，还要保存梯度、FP32 master weight、Adam 的一阶/二阶动量”。

## 为什么常说是 N*18

一种常见混合精度 AdamW 账本是：

| 项 | dtype | 每参数 bytes | 说明 |
| --- | --- | ---: | --- |
| 计算用参数 | FP16/BF16 | `2` | forward/backward 真正参与计算的半精度权重 |
| FP32 master weights | FP32 | `4` | optimizer 更新用的高精度主权重 |
| 梯度 | FP32 | `4` | 有些混合精度实现会保留/归约 FP32 梯度 |
| AdamW 一阶矩 `m` | FP32 | `4` | momentum / first moment |
| AdamW 二阶矩 `v` | FP32 | `4` | variance / second moment |
| 合计 | - | `18` | `2 + 4 + 4 + 4 + 4` |

所以：

```text
model_states_bytes ~= N * (2 + 4 + 4 + 4 + 4)
                   ~= N * 18
```

AdamW 相比 Adam 多了 decoupled weight decay，但 weight decay 本身通常不额外引入一份 `N` 规模的长期状态。

## 为什么有时也会看到 N*16

另一种常见账本把梯度按半精度算：

| 项 | dtype | 每参数 bytes |
| --- | --- | ---: |
| 计算用参数 | FP16/BF16 | `2` |
| 半精度梯度 | FP16/BF16 | `2` |
| FP32 master weights | FP32 | `4` |
| AdamW 一阶矩 `m` | FP32 | `4` |
| AdamW 二阶矩 `v` | FP32 | `4` |
| 合计 | - | `16` |

所以：

```text
model_states_bytes ~= N * 16
```

`N*16` 和 `N*18` 的差别主要来自梯度到底按半精度还是 FP32 算，以及框架内部有没有额外 gradient bucket、parameter bucket、padding/alignment、master copy 等实现细节。

工程上如果只是快速判断“朴素 full AdamW 单卡能不能放下”，用 `N*18` 更保守，也更接近很多混合精度训练教程里的估算口径。

## 27B 模型的例子

令：

```text
N = 27B = 27 * 10^9
```

只看半精度参数本身：

```text
params ~= 27e9 * 2 bytes
       ~= 54 GB
       ~= 50.3 GiB
```

按 `N*18` 估算朴素混合精度 AdamW 模型状态：

```text
model states ~= 27e9 * 18 bytes
             ~= 486 GB
             ~= 452.6 GiB
```

按 `N*16` 估算：

```text
model states ~= 27e9 * 16 bytes
             ~= 432 GB
             ~= 402.3 GiB
```

这还没有算 activation、临时 buffer、CUDA workspace、通信 bucket、显存碎片等。因此 27B 朴素全量 AdamW 训练不可能直接塞进一张 80GB GPU。

## 完整训练显存还要加 activation

训练总显存可以粗略拆成：

```text
total_memory ~= model_states + activations + temporary_buffers
```

其中：

```text
model_states ~= N * 16 到 N * 18 bytes
```

activation 才主要和 batch size 相关：

```text
activations ~= batch_size * seq_len * hidden_size * num_layers * 若干系数
```

这里的“若干系数”取决于模型结构、attention 实现、MLP 中间激活、是否保存 dropout mask、是否使用 activation checkpointing、是否使用 FlashAttention 等。

大白话：参数状态是“模型有多大”的账；activation 是“这一批数据有多大、序列多长、保存多少中间结果”的账。

## Activation checkpointing 会改变什么

如果不开 activation checkpointing，反向传播需要保存很多 forward 中间结果，activation 显存会很大。

如果开 activation checkpointing：

```text
activation memory 下降
recompute compute 上升
```

大白话：少存一点，中途丢掉一些 activation；反向时需要再算一遍丢掉的部分。显存省了，但 step time 可能变长。

LAZY-Train 讨论的核心就是在这个地方继续做调度：

- 哪些 activation 留在 GPU。
- 哪些 activation 反向时重算。
- 哪些 activation offload 到 CPU。
- offload/reload 是否能藏进计算窗口里，不让 GPU 长时间等 PCIe。

## FP8 和 BF16 混合精度训练有什么区别

先说结论：

```text
BF16 mixed precision:
  常见含义是 forward/backward 主要用 BF16，optimizer states 仍常用 FP32。

FP8 mixed precision:
  常见含义是部分 GEMM/Linear 的输入、权重、梯度临时量用 FP8 参与计算；
  但参数主副本、optimizer states、LayerNorm/Softmax/Loss 等通常仍在高精度。
```

大白话：BF16 mixed precision 是“用 16-bit 来算大部分模型计算”；FP8 mixed precision 是“把最重的矩阵乘法再压到 8-bit 去算”。但 FP8 不是把训练里所有东西都变成 8-bit。

### BF16 mixed precision

BF16 的特点是：

- 一个数占 `2 bytes`。
- 指数范围接近 FP32，训练时通常比 FP16 更不容易因为动态范围不够而炸。
- 大多数 Transformer forward/backward 可以直接用 BF16。
- AdamW 的 `m/v`、很多 master weights、部分归一化或 loss 相关计算仍然常用 FP32。

所以朴素 BF16 mixed precision AdamW 的模型状态估算仍然经常是：

```text
N * 16 到 N * 18 bytes
```

也就是前面讲的半精度参数、梯度、FP32 master weight、AdamW 一阶/二阶矩。

### FP8 mixed precision

FP8 的特点是：

- 一个数占 `1 byte`，比 BF16 再小一半。
- FP8 动态范围和精度都更紧，必须配合 scaling factor、amax history、per-tensor 或 per-block scaling 等 recipe。
- 常见 FP8 框架主要把 Linear/GEMM 放到 FP8；Attention、LayerNorm、Softmax、Loss 等很多操作默认仍然高精度。
- 权重经常以 BF16/FP16/FP32 等高精度保存，然后在 forward/backward 的 GEMM 前量化成 FP8。
- backward 里的 output gradients、weight gradients 相关 GEMM 也可能使用 FP8 临时量。

所以标准 FP8 training 更准确地说是：

```text
高精度长期状态 + FP8 计算/通信/临时缓存
```

而不是：

```text
所有参数、梯度、optimizer states 都是 FP8
```

### 显存账本上到底省哪里

| 项 | BF16 mixed precision | 标准 FP8 mixed precision |
| --- | --- | --- |
| 持久参数 | 常见 BF16/FP16，或配 FP32 master | 常见仍有高精度参数/主副本 |
| GEMM 输入/权重临时量 | BF16 | 可量化到 FP8 |
| GEMM 梯度相关临时量 | BF16/FP16/FP32，依实现 | 可量化到 FP8 |
| Linear 层吞吐 | BF16 Tensor Core | FP8 Tensor Core，通常更快 |
| Activation 显存 | 常见 BF16 | 部分 FP8 recipe 可减少一部分，但不是所有 activation |
| AdamW `m/v` | 常见 FP32 | 标准 TE FP8 不自动变 FP8 |
| FP32 master weights | 常见存在 | 仍常见存在 |
| LayerNorm/Softmax/Loss | 高精度 | 通常仍高精度 |

因此做容量估算时，不能简单把：

```text
N * 16 或 N * 18
```

替换成：

```text
N * 8
```

更稳妥的说法是：

```text
标准 FP8 mixed precision:
  主要减少部分计算临时量、activation/通信量，并提升吞吐；
  不默认消灭 FP32 master weights 和 AdamW m/v。
```

### FP8 optimizer states 是另一件事

有些系统会进一步做低精度 optimizer，例如：

- 把梯度和 all-reduce 通信用 8-bit。
- 把一阶 optimizer state 压到 8-bit。
- 把二阶 optimizer state 压到 FP16 或其他低精度。

这类方案和“标准 Transformer Engine FP8 计算”不是同一层东西。它们可能显著降低 `m/v` 的内存，但会带来数值稳定性、实现兼容性、分布式通信和 checkpoint 格式的额外问题。

大白话：FP8 compute 是“矩阵乘法更省更快”；FP8/8-bit optimizer 是“AdamW 的账本也压缩”。我们讨论 284B full training 是否可行时，真正卡住的是后者。

### 对 284B 的启发

对于 `284B` 参数：

```text
BF16 参数本身 ~= 284B * 2 bytes = 568GB
FP8 参数本身  ~= 284B * 1 byte  = 284GB
```

这看起来省了一半参数显存。但如果 AdamW `m/v` 仍是 FP32：

```text
AdamW m/v ~= 284B * 8 bytes ~= 2.27TB ~= 2.07TiB
```

所以 FP8 compute 对吞吐和一部分显存有帮助，但如果 optimizer states 仍是普通 AdamW 精度，284B 全参数训练仍然会被 CPU/GPU 的模型状态内存卡住。

## CPUAdam / ZeRO / Offload 后不能直接用 N*18 当 GPU 显存

`N*18` 适合描述“朴素 full AdamW，每张 GPU 都保存完整模型状态”的情况。

如果用了 DeepSpeed CPUAdam、ZeRO、FSDP、optimizer offload、parameter offload，GPU 显存账本就变了。

### CPUAdam / optimizer offload

常见情况是：

```text
CPU 上:
  FP32 master weights
  AdamW m/v
  部分或全部梯度/优化器状态

GPU 上:
  当前计算需要的半精度参数
  当前 step 的 activation/checkpoint
  梯度 buffer、通信 buffer、临时 workspace
```

所以 GPU 上不再是完整 `N*18`，但代价是 CPU-GPU 通信变多。

这也就是我们在 LAZY-Train 建模里要显式考虑：

```text
参数 H2D: CPU -> GPU
梯度 D2H: GPU -> CPU
activation D2H/H2D: activation offload/reload
```

它们会抢同一个 PCIe/NVLink 通信资源池。

### ZeRO 分片

如果有 `P` 张卡，ZeRO 会把一部分模型状态切开：

| 策略 | 大概含义 |
| --- | --- |
| ZeRO-1 | optimizer states 分片 |
| ZeRO-2 | optimizer states + gradients 分片 |
| ZeRO-3 | optimizer states + gradients + parameters 分片 |

粗略地说，分片越彻底，单卡长期常驻的模型状态越少，但通信和调度复杂度越高。

## GB 和 GiB 不要混用

厂商常说的 GB 是十进制：

```text
1 GB = 10^9 bytes
```

程序里常看到的 GiB 是二进制：

```text
1 GiB = 1024^3 bytes
```

所以 `54 GB` 换成程序里常见的 GiB 是：

```text
54e9 / 1024^3 ~= 50.3 GiB
```

H100 80GB 的 `80GB` 也是十进制口径，`nvidia-smi` 里看到的 `81559 MiB` 约等于 `79.6 GiB`。

## 快速估算公式

朴素 full AdamW 混合精度训练：

```text
模型状态:
  保守估算 ~= N * 18 bytes
  偏紧估算 ~= N * 16 bytes

总训练显存:
  ~= 模型状态 + activation + temporary buffers
```

对于 27B：

```text
半精度参数本身 ~= 54 GB
朴素 AdamW 模型状态 ~= 432 到 486 GB
再加 activation 和各种 buffer
```

FP8 mixed precision：

```text
标准 FP8 compute:
  不能直接把模型状态估算改成 N * 8。

只有额外引入 8-bit optimizer / FP8 optimizer states:
  才能真正压低 AdamW m/v 这类长期状态。
```

结论：`N*18` 这个说法是对的，但它描述的是朴素全量 AdamW 混合精度训练的模型状态显存估算；一旦使用 CPUAdam、ZeRO、FSDP、parameter/optimizer offload，就不能把 `N*18` 直接当成单卡 GPU 显存需求，而要分清楚哪些状态在 GPU、哪些状态在 CPU、哪些状态只是通信流量。FP8 mixed precision 主要改变计算和部分临时/通信张量；除非 optimizer states 也被低精度化，否则 AdamW 的长期状态账本仍然是大头。

## 参考资料

- [NVIDIA Transformer Engine: Low precision training](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/introduction/introduction.html)
- [NVIDIA Transformer Engine: Using FP8 and FP4 with Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html)
- [HuggingFace Accelerate: Low Precision Training Methods](https://huggingface.co/docs/accelerate/en/usage_guides/low_precision_training)
