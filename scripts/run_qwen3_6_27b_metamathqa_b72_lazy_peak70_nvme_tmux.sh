#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data2/dataarc/wuxiaojun/RL/LazyTrain}"
GPU_ID="${GPU_ID:-3}"
CONFIG="${CONFIG:-${ROOT}/examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme.yaml}"
BATCH_SIZE="${BATCH_SIZE:-72}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
NUM_STEPS="${NUM_STEPS:-3841}"
WANDB_PROJECT="${WANDB_PROJECT:-LazyTrain}"
NVME_PREFETCH_DISTANCE="${NVME_PREFETCH_DISTANCE:-0}"
NVME_OFFLOAD_CLEANUP="${NVME_OFFLOAD_CLEANUP:-1}"
NVME_STALE_CLEANUP_HOURS="${NVME_STALE_CLEANUP_HOURS:-24}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
SESSION="${SESSION:-lazytrain_qwen36_b72_lazy_peak70_nvme_v5_cpu15_refhybrid_gds_prefetch0_gpu${GPU_ID}_${RUN_STAMP}}"

PYTHON="${ROOT}/.venv/bin/python3"
TRAIN_PY="${ROOT}/examples/sft/train.py"
CLEANUP_PY="${ROOT}/scripts/cleanup_lazy_nvme_offload.py"
SCHEDULE="${SCHEDULE:-${ROOT}/schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu15_refhybrid_pcie_nvme_pool.json}"
NVME_OFFLOAD_DIR="${NVME_OFFLOAD_DIR:-${ROOT}/nvme_offload/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme_cpu15_refhybrid_${RUN_STAMP}}"
LOG_FILE="${LOG_FILE:-${ROOT}/logs/qwen3_6_27b_metamathqa_lazy_peak70_nvme_v5_cpu15_refhybrid_gds_prefetch0_b72_gpu${GPU_ID}_${RUN_STAMP}.log}"
METRICS_JSONL="${METRICS_JSONL:-${ROOT}/metrics/qwen3_6_27b_metamathqa_lazy_peak70_nvme_v5_cpu15_refhybrid_gds_prefetch0_b72_gpu${GPU_ID}_${RUN_STAMP}.jsonl}"
FINAL_MODEL_DIR="${FINAL_MODEL_DIR:-${ROOT}/outputs/qwen3_6_27b_metamathqa_lazy_peak70_nvme_v5_cpu15_refhybrid_gds_prefetch0_b72_gpu${GPU_ID}_${RUN_STAMP}/final_model}"

if [ ! -x "${PYTHON}" ]; then
  echo "Missing Python env: ${PYTHON}" >&2
  echo "Create/copy the uv .venv first." >&2
  exit 1
fi

if [ ! -f "${CONFIG}" ]; then
  echo "Missing LAZY NVMe config: ${CONFIG}" >&2
  exit 1
fi

if [ ! -f "${SCHEDULE}" ]; then
  echo "Missing LAZY NVMe schedule: ${SCHEDULE}" >&2
  exit 1
fi

if [ ! -f "${CLEANUP_PY}" ]; then
  echo "Missing NVMe cleanup helper: ${CLEANUP_PY}" >&2
  exit 1
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  exit 1
fi

mkdir -p "${ROOT}/logs" "${ROOT}/metrics" "$(dirname "${FINAL_MODEL_DIR}")" "${NVME_OFFLOAD_DIR}"

if [ "${NVME_OFFLOAD_CLEANUP}" = "1" ]; then
  "${PYTHON}" "${CLEANUP_PY}" \
    --root "${ROOT}/nvme_offload" \
    --min-age-hours "${NVME_STALE_CLEANUP_HOURS}" \
    --exclude-run-dir "${NVME_OFFLOAD_DIR}" \
    --execute \
    >> "${LOG_FILE}.cleanup" 2>&1 || true
fi

echo "Starting LAZY-Train peak70 + NVMe tier:"
echo "  session=${SESSION}"
echo "  gpu=${GPU_ID}"
echo "  config=${CONFIG}"
echo "  schedule=${SCHEDULE}"
echo "  nvme_offload_dir=${NVME_OFFLOAD_DIR}"
echo "  nvme_mode=gds"
echo "  nvme_prefetch_distance=${NVME_PREFETCH_DISTANCE}"
echo "  nvme_offload_cleanup=${NVME_OFFLOAD_CLEANUP}"
echo "  nvme_stale_cleanup_hours=${NVME_STALE_CLEANUP_HOURS}"
echo "  batch_size=${BATCH_SIZE}"
echo "  max_seq_len=${MAX_SEQ_LEN}"
echo "  num_steps=${NUM_STEPS}"
echo "  log=${LOG_FILE}"
echo "  cleanup_log=${LOG_FILE}.cleanup"
echo "  metrics=${METRICS_JSONL}"
echo "  final_model=${FINAL_MODEL_DIR}"

tmux new-session -d -s "${SESSION}" \
  "cd '${ROOT}' && \
   export PATH='${ROOT}/.venv/bin':\$PATH && \
   export UV_PROJECT_ENVIRONMENT='${ROOT}/.venv' && \
   export CUDA_VISIBLE_DEVICES='${GPU_ID}' && \
   export WANDB_PROJECT='${WANDB_PROJECT}' && \
   export PYTHONUNBUFFERED=1 && \
   export MEGATRAIN_METRICS_JSONL='${METRICS_JSONL}' && \
   export MEGATRAIN_FINAL_MODEL_DIR='${FINAL_MODEL_DIR}' && \
   export MEGATRAIN_LAZY_SCHEDULE_PATH='${SCHEDULE}' && \
   export MEGATRAIN_LAZY_NVME_OFFLOAD_DIR='${NVME_OFFLOAD_DIR}' && \
   export MEGATRAIN_LAZY_NVME_PREFETCH_DISTANCE='${NVME_PREFETCH_DISTANCE}' && \
   trap 'status=\$?; if [ \"${NVME_OFFLOAD_CLEANUP}\" = \"1\" ]; then \"${PYTHON}\" \"${CLEANUP_PY}\" --root \"${ROOT}/nvme_offload\" --run-dir \"${NVME_OFFLOAD_DIR}\" --execute --ignore-live-pids >> \"${LOG_FILE}.cleanup\" 2>&1 || true; fi; exit \$status' EXIT INT TERM && \
   '${PYTHON}' -u '${TRAIN_PY}' \
     --config '${CONFIG}' \
     --batch-size '${BATCH_SIZE}' \
     --max-seq-len '${MAX_SEQ_LEN}' \
     --num-steps '${NUM_STEPS}' \
     > '${LOG_FILE}' 2>&1"

echo "Started. Monitor with:"
echo "  tmux attach -t ${SESSION}"
echo "  tail -f ${LOG_FILE}"
