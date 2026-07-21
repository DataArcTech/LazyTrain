# LazyTrain Run Scripts

四个主实验版本入口如下，batch size 默认都对齐为 72：

| Version | Purpose | Script | Config |
| --- | --- | --- | --- |
| `baseline` | MegaTrain/CPUAdam baseline，不启用 LAZY schedule | `run_qwen3_6_27b_metamathqa_b72_baseline_tmux.sh` | `../examples/sft/configs/qwen3_6_27b_metamathqa_b72_baseline.yaml` |
| `alpha` | LAZY peak70，PySCIPOpt 在 GPU/CPU/recompute 之间调度 activation | `run_qwen3_6_27b_metamathqa_b72_lazy_peak70_tmux.sh` | `../examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70.yaml` |
| `8bit_optim` | alpha + hybrid 8-bit optimizer state + fast grad clip | `run_qwen3_6_27b_metamathqa_b72_lazy_peak70_8bit_optim_tmux.sh` | `../examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit.yaml` |
| `nvme` | 8bit_optim + NVMe 第三层 activation storage MIP，默认 v5/CPU15/NVMe1/refhybrid path + `lazy_nvme_mode=gds` + 保守 prefetch0 同步读回 | `run_qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_tmux.sh` | `../examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme.yaml` |

保留的实验脚本：

| Script | Meaning |
| --- | --- |
| `run_qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_tmux.sh` | `8bit_optim` 的原始脚本名，仍可直接使用 |
| `run_qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_tmux.sh` | 全量 CPU AdamW 8-bit 慢速内存研究路径，不是当前推荐的 `8bit_optim` 主版本 |
| `run_qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu15_tmux.sh` | NVMe/v5 CPU15/refhybrid 的显式脚本名；当前 `nvme` 主脚本默认已经指向同一 schedule |
| `run_qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu14_tmux.sh` | NVMe/v3 CPU14/refhybrid 的历史对照脚本 |

常用启动方式：

```bash
GPU_ID=3 ./scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_tmux.sh
```

NVMe 版的临时 activation 文件目录写在 YAML 的
`memory.lazy_nvme_offload_dir` 中；主脚本默认会用带 `RUN_STAMP` 的独立目录，
并在进程退出时删除本次 run 的整个 offload 子目录。脚本启动前还会调用
`cleanup_lazy_nvme_offload.py` 清理 24 小时以上、且没有活跃 PID 文件的旧
run 目录；预清理会显式排除本次 run 目录，避免把刚创建、还没写入 activation
文件的活跃目录删掉。清理日志写到 `<train_log>.cleanup`。脚本会导出
`MEGATRAIN_LAZY_SCHEDULE_PATH` 和 `MEGATRAIN_LAZY_NVME_OFFLOAD_DIR`，所以
`SCHEDULE=...` / `NVME_OFFLOAD_DIR=...` 的命令行 override 会真正覆盖 YAML。
默认模式是
`memory.lazy_nvme_mode: "gds"`，即 cuFile/GDS API 直接读写 CUDA tensor；
`"cpu_staging"` 只作为显式 fallback。

默认 NVMe/v5 schedule 是：

```bash
../schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu15_refhybrid_pcie_nvme_pool.json
```

旧 CPU14/refhybrid、CPU14 v2 和 CPU8/NVMe11 schedule 保留在：

```bash
../schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu14_refhybrid_pcie_nvme_pool.json
../schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu14_pcie_nvme_pool.json
../schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_pcie_nvme_pool.json
```

当前 NVMe 主线默认使用保守同步读回：`lazy_nvme_prefetch_distance: 0`。prefetch2
路径仍保留给 profiling 和后续修复，但 GPU3 full probe 在 step6 出现过
`grad_norm=nan`，因此默认入口先回到稳定路径。若要显式测试 prefetch2，可以启动时
设置 `NVME_PREFETCH_DISTANCE=2`。

临时文件清理默认开启：`NVME_OFFLOAD_CLEANUP=1`。若要保留现场调试，可显式设置
`NVME_OFFLOAD_CLEANUP=0`。启动前清理阈值可以用
`NVME_STALE_CLEANUP_HOURS=48` 这类环境变量调整。

手工查看哪些目录会被清理：

```bash
.venv/bin/python3 scripts/cleanup_lazy_nvme_offload.py \
  --root /data2/dataarc/wuxiaojun/RL/LazyTrain/nvme_offload \
  --min-age-hours 24
```

确认无误后才加 `--execute`。这个工具只清理 `root` 的直接子目录，不会递归扫描
整个盘，也不会跟随 symlink；默认也会跳过包含活跃 PID activation 文件的目录。
