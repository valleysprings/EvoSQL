#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export GRPO_DATASET="${GRPO_DATASET:-${DATASET:-synsql}}"
export DATASET="${DATASET:-${GRPO_DATASET}}"
export GRPO_JOBS=q34
export GRPO_GPU_GROUP="${GRPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
export Q34_GPU_GROUP="${Q34_GPU_GROUP:-$GRPO_GPU_GROUP}"

exec "${SCRIPT_DIR}/qwen_dual_grpo.sh" "$@"
