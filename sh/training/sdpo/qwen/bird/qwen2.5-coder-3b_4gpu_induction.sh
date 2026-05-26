#!/bin/bash
# qwen2.5-coder-3b: 4-GPU induction SDPO
set -euo pipefail

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export BAKA_CONDA_ENV="${BAKA_CONDA_ENV:-sqlr2}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET="${DATASET:-bird}"
export DATASET
source "${SDPO_DIR}/common_config.sh"

MODEL_SELECTOR="qwen2.5-coder-3b"
DATASET="${DATASET:-bird}"
TRAINING_FLAVOR="full"
RUN_TAG="4gpu_induction"
# GPU_GROUP="${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
GPU_GROUP="${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-4,5,6,7}}"

echo "========================================================================"
echo "qwen2.5-coder-3b | 4-GPU induction SDPO | ${TRAINING_FLAVOR}"
echo "  GPUs: ${GPU_GROUP}"
echo "  induction: execution result -> query, privileged = gold SQL query"
echo "  direct full training, no LoRA"
echo "========================================================================"

run_stage() {
  local stage_script="$1" label="$2"
  local log_dir="${PROJECT_ROOT}/logs/training/sdpo/${TRAINING_FLAVOR}/${label}/launcher/${DATASET}/${MODEL_SELECTOR}"
  local log_file="${log_dir}/${RUN_TAG}.log"
  local env_args=(
    CUDA_VISIBLE_DEVICES="$GPU_GROUP"
    NUM_GPUS_PER_NODE=4
    GPU_ENV="4GPU"
    MODEL_SELECTOR="$MODEL_SELECTOR"
    DATASET="$DATASET"
    SDPO_TRAINING_FLAVOR="full"
    LORA_PROFILE=""
    LORA_RANK=0
    LORA_ALPHA=0
    LORA_ADAPTER_PATH=""
    STAGE2_INIT_MODE=stage1
  )
  mkdir -p "$log_dir"
  echo "[${RUN_TAG}] GPUs ${GPU_GROUP} starting... log=${log_file}"
  env "${env_args[@]}" bash "$stage_script" \
  > "$log_file" 2>&1
  echo "[${RUN_TAG}] Done."
}

run_stage "${SDPO_DIR}/standard/induction.sh" "induction"

echo "qwen2.5-coder-3b 4-GPU induction completed!"
