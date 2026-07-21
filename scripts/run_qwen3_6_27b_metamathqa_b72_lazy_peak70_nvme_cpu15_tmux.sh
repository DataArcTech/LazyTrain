#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data2/dataarc/wuxiaojun/RL/LazyTrain}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
GPU_ID="${GPU_ID:-3}"

export ROOT
export GPU_ID
export RUN_STAMP
export CONFIG="${CONFIG:-${ROOT}/examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme.yaml}"
export SCHEDULE="${SCHEDULE:-${ROOT}/schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu15_refhybrid_pcie_nvme_pool.json}"
export NVME_OFFLOAD_DIR="${NVME_OFFLOAD_DIR:-${ROOT}/nvme_offload/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu15_refhybrid_${RUN_STAMP}}"
export SESSION="${SESSION:-lazytrain_qwen36_b72_lazy_peak70_nvme_v5_cpu15_refhybrid_gds_prefetch0_gpu${GPU_ID}_${RUN_STAMP}}"
export LOG_FILE="${LOG_FILE:-${ROOT}/logs/qwen3_6_27b_metamathqa_lazy_peak70_nvme_v5_cpu15_refhybrid_gds_prefetch0_b72_gpu${GPU_ID}_${RUN_STAMP}.log}"
export METRICS_JSONL="${METRICS_JSONL:-${ROOT}/metrics/qwen3_6_27b_metamathqa_lazy_peak70_nvme_v5_cpu15_refhybrid_gds_prefetch0_b72_gpu${GPU_ID}_${RUN_STAMP}.jsonl}"
export FINAL_MODEL_DIR="${FINAL_MODEL_DIR:-${ROOT}/outputs/qwen3_6_27b_metamathqa_lazy_peak70_nvme_v5_cpu15_refhybrid_gds_prefetch0_b72_gpu${GPU_ID}_${RUN_STAMP}/final_model}"

exec "${ROOT}/scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_tmux.sh"
