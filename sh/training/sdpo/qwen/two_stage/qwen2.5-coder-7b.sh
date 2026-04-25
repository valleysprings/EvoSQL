#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL_SELECTOR="${MODEL_SELECTOR:-qwen2.5-coder-7b}" \
DATASET="${DATASET:-bird}" \
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}" \
GPU_ENV="${GPU_ENV:-8GPU}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
bash "${SDPO_DIR}/standard/two_stage.sh" "$@"
