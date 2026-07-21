#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data2/dataarc/wuxiaojun/RL/LazyTrain}"

# Canonical 8bit_optim entrypoint. It delegates to the current recommended
# hybrid 8-bit optimizer runner, which keeps DeepSpeed CPUAdam as the fast path.
exec "${ROOT}/scripts/run_qwen3_6_27b_metamathqa_b72_lazy_peak70_hybrid8bit_tmux.sh"
