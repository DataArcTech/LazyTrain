#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data2/dataarc/wuxiaojun/RL/LazyTrain}"
GPU_ID="${GPU_ID:-2}"
CONFIG="${CONFIG:-${ROOT}/examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt.yaml}"
BATCH_SIZE="${BATCH_SIZE:-72}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
NUM_STEPS="${NUM_STEPS:-3841}"
WANDB_PROJECT="${WANDB_PROJECT:-LazyTrain}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
SESSION="${SESSION:-lazytrain_qwen36_b72_lazy_peak70_8bitopt_gpu${GPU_ID}_${RUN_STAMP}}"
ALLOW_SLOW_8BIT_FULL="${ALLOW_SLOW_8BIT_FULL:-0}"

PYTHON="${ROOT}/.venv/bin/python3"
TRAIN_PY="${ROOT}/examples/sft/train.py"
SCHEDULE="${ROOT}/schedules/qwen3_6_27b_metamathqa_b72_lazy_peak70_8bitopt_pcie_pool.json"
LOG_FILE="${LOG_FILE:-${ROOT}/logs/qwen3_6_27b_metamathqa_lazy_peak70_8bitopt_b72_gpu${GPU_ID}_${RUN_STAMP}.log}"
METRICS_JSONL="${METRICS_JSONL:-${ROOT}/metrics/qwen3_6_27b_metamathqa_lazy_peak70_8bitopt_b72_gpu${GPU_ID}_${RUN_STAMP}.jsonl}"
FINAL_MODEL_DIR="${FINAL_MODEL_DIR:-${ROOT}/outputs/qwen3_6_27b_metamathqa_lazy_peak70_8bitopt_b72_gpu${GPU_ID}_${RUN_STAMP}/final_model}"

if [ ! -x "${PYTHON}" ]; then
  echo "Missing Python env: ${PYTHON}" >&2
  echo "Create/copy the uv .venv first." >&2
  exit 1
fi

if [ ! -f "${CONFIG}" ]; then
  echo "Missing LAZY 8-bit optimizer config: ${CONFIG}" >&2
  exit 1
fi

if [ ! -f "${SCHEDULE}" ]; then
  echo "Missing LAZY 8-bit optimizer schedule: ${SCHEDULE}" >&2
  exit 1
fi

if [ "${NUM_STEPS}" -gt 1 ] && [ "${ALLOW_SLOW_8BIT_FULL}" != "1" ]; then
  echo "Refusing to start multi-step CPU AdamW 8-bit run without ALLOW_SLOW_8BIT_FULL=1." >&2
  echo "The current CPU 8-bit optimizer is memory-saving and experimental; DeepSpeed CPUAdam remains the default speed path." >&2
  echo "Run a smoke test with NUM_STEPS=1, or explicitly set ALLOW_SLOW_8BIT_FULL=1." >&2
  exit 1
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  exit 1
fi

mkdir -p "${ROOT}/logs" "${ROOT}/metrics" "$(dirname "${FINAL_MODEL_DIR}")"

echo "Starting LAZY-Train peak70 + CPU AdamW 8-bit:"
echo "  session=${SESSION}"
echo "  gpu=${GPU_ID}"
echo "  config=${CONFIG}"
echo "  schedule=${SCHEDULE}"
echo "  batch_size=${BATCH_SIZE}"
echo "  max_seq_len=${MAX_SEQ_LEN}"
echo "  num_steps=${NUM_STEPS}"
echo "  log=${LOG_FILE}"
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
   exec '${PYTHON}' -u '${TRAIN_PY}' \
     --config '${CONFIG}' \
     --batch-size '${BATCH_SIZE}' \
     --max-seq-len '${MAX_SEQ_LEN}' \
     --num-steps '${NUM_STEPS}' \
     > '${LOG_FILE}' 2>&1"

echo "Started. Monitor with:"
echo "  tmux attach -t ${SESSION}"
echo "  tail -f ${LOG_FILE}"
