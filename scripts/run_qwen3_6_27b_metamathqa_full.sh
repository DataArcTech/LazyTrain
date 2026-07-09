#!/usr/bin/env bash
set -euo pipefail

ROOT="/data2/dataarc/wuxiaojun/RL/LazyTrain"
SPLIT_DIR="${ROOT}/data/metamathqa_modelscope_70_30"
DATA_DIR="${SPLIT_DIR}/train"
TEST_DIR="${SPLIT_DIR}/test"
CONFIG="${CONFIG:-${ROOT}/examples/sft/configs/qwen3_6_27b_metamathqa_full.yaml}"
BATCH_SIZE="${BATCH_SIZE:-72}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"

cd "${ROOT}"

: "${WANDB_API_KEY:?Set WANDB_API_KEY before running this script}"

export UV_PROJECT_ENVIRONMENT="${ROOT}/.venv"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export WANDB_PROJECT="${WANDB_PROJECT:-LazyTrain}"
export PYTHONUNBUFFERED=1

mkdir -p "${ROOT}/logs" "${ROOT}/metrics"

if [ ! -d "${DATA_DIR}" ] || [ ! -d "${TEST_DIR}" ]; then
  uv run --no-sync python "${ROOT}/scripts/prepare_metamathqa_modelscope_70_30.py" \
    --output "${SPLIT_DIR}"
fi

DATASET_LEN="$(
  uv run --no-sync python - <<PY
from datasets import load_from_disk
ds = load_from_disk("${DATA_DIR}")
print(len(ds))
PY
)"

NUM_STEPS="${NUM_STEPS:-$(( (DATASET_LEN + BATCH_SIZE - 1) / BATCH_SIZE ))}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${ROOT}/logs/qwen3_6_27b_metamathqa_full_${RUN_STAMP}.log"
FINAL_MODEL_DIR="${FINAL_MODEL_DIR:-${ROOT}/outputs/qwen3_6_27b_metamathqa_70_30_cpuadam_${RUN_STAMP}/final_model}"
TRAIN_METRICS_JSONL="${TRAIN_METRICS_JSONL:-${ROOT}/metrics/qwen3_6_27b_metamathqa_70_30_cpuadam_train_${RUN_STAMP}.jsonl}"
EM_JSONL="${EM_JSONL:-${ROOT}/metrics/qwen3_6_27b_metamathqa_70_30_cpuadam_em_${RUN_STAMP}.jsonl}"
EM_METRICS_JSON="${EM_METRICS_JSON:-${ROOT}/metrics/qwen3_6_27b_metamathqa_70_30_cpuadam_em_${RUN_STAMP}.json}"

export MEGATRAIN_FINAL_MODEL_DIR="${FINAL_MODEL_DIR}"
export MEGATRAIN_METRICS_JSONL="${TRAIN_METRICS_JSONL}"

echo "DATASET_LEN=${DATASET_LEN}"
echo "TEST_LEN=$(uv run --no-sync python - <<PY
from datasets import load_from_disk
print(len(load_from_disk("${TEST_DIR}")))
PY
)"
echo "BATCH_SIZE=${BATCH_SIZE}"
echo "MAX_SEQ_LEN=${MAX_SEQ_LEN}"
echo "NUM_STEPS=${NUM_STEPS}"
echo "LOG_FILE=${LOG_FILE}"
echo "TRAIN_METRICS_JSONL=${TRAIN_METRICS_JSONL}"
echo "FINAL_MODEL_DIR=${FINAL_MODEL_DIR}"
echo "EM_JSONL=${EM_JSONL}"

uv run --no-sync python "${ROOT}/examples/sft/train.py" \
  --config "${CONFIG}" \
  --batch-size "${BATCH_SIZE}" \
  --max-seq-len "${MAX_SEQ_LEN}" \
  --num-steps "${NUM_STEPS}" \
  2>&1 | tee "${LOG_FILE}"

if [ "${RUN_FINAL_EM:-1}" = "1" ]; then
  uv run --no-sync python "${ROOT}/scripts/eval_metamathqa_em.py" \
    --model "${FINAL_MODEL_DIR}" \
    --dataset "${TEST_DIR}" \
    --batch-size "${EM_BATCH_SIZE:-4}" \
    --max-seq-len "${MAX_SEQ_LEN}" \
    --max-new-tokens "${EM_MAX_NEW_TOKENS:-256}" \
    --template "qwen3_5_nothink" \
    --output-jsonl "${EM_JSONL}" \
    --metrics-json "${EM_METRICS_JSON}" \
    --wandb-project "${WANDB_PROJECT}" \
    --wandb-name "qwen3.6-27b-metamathqa-test-em-${RUN_STAMP}" \
    --wandb-group "qwen3.6-27b-metamathqa-70-30-b72-cpuadam" \
    2>&1 | tee -a "${LOG_FILE}"
fi
