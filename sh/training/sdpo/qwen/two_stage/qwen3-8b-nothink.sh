#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL_SELECTOR="${MODEL_SELECTOR:-qwen3-8b-nothink}" \
DATASET="${DATASET:-bird}" \
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}" \
GPU_ENV="${GPU_ENV:-8GPU}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
bash "${SDPO_DIR}/standard/two_stage.sh" "$@"
