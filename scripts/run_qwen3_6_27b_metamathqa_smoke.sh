#!/usr/bin/env bash
set -euo pipefail

ROOT="/data2/dataarc/wuxiaojun/RL/LazyTrain"
DATA_DIR="${ROOT}/data/metamathqa_modelscope_smoke"
CONFIG="${ROOT}/examples/sft/configs/qwen3_6_27b_metamathqa_smoke.yaml"
LIMIT="${METAMATH_LIMIT:-512}"

cd "${ROOT}"

: "${WANDB_API_KEY:?Set WANDB_API_KEY before running this script}"

export UV_PROJECT_ENVIRONMENT="${ROOT}/.venv"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export WANDB_PROJECT="${WANDB_PROJECT:-LazyTrain}"
export PYTHONUNBUFFERED=1

mkdir -p "${ROOT}/logs"

if [ ! -d "${DATA_DIR}" ]; then
  uv run --no-sync python "${ROOT}/scripts/prepare_metamathqa_modelscope.py" \
    --output "${DATA_DIR}" \
    --limit "${LIMIT}"
fi

LOG_FILE="${ROOT}/logs/qwen3_6_27b_metamathqa_smoke_$(date +%Y%m%d_%H%M%S).log"

uv run --no-sync python "${ROOT}/examples/sft/train.py" --config "${CONFIG}" 2>&1 | tee "${LOG_FILE}"
