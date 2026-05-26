#!/bin/bash
# qwen2.5-coder-3b: 4-GPU reverse deduction (from induction checkpoint)
set -euo pipefail

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export BAKA_CONDA_ENV="${BAKA_CONDA_ENV:-sqlr2}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET="${DATASET:-synsql}"
export DATASET
source "${SDPO_DIR}/common_config.sh"

MODEL_SELECTOR="qwen2.5-coder-3b"
DATASET="${DATASET:-synsql}"
TRAINING_FLAVOR="full"
GPU_GROUP="${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
REVERSE_DEDUCTION_DIR_NAME="${REVERSE_DEDUCTION_DIR_NAME:-reverse_deduction_from_induction}"

prepare_run_context "$MODEL_SELECTOR"

INDUCTION_OUTPUT_DIR="${INDUCTION_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/${SDPO_STAGE2_OUTPUT_DIR_NAME:-stage2_induction}/$MODEL_ENV}"

resolve_actor_ckpt_arg() {
  local ckpt_arg="$1"
  if [[ "$ckpt_arg" == */latest_checkpointed_iteration.txt ]]; then
    local marker_dir step step_dir
    marker_dir="$(cd "$(dirname "$ckpt_arg")" && pwd)"
    step="$(tr -d '[:space:]' < "$ckpt_arg")"
    step_dir="${marker_dir}/global_step_${step}"
    if [ -d "${step_dir}/actor/huggingface" ]; then
      echo "${step_dir}/actor/huggingface"
    elif [ -d "${step_dir}/actor" ]; then
      echo "${step_dir}/actor"
    elif [ -d "${step_dir}/huggingface" ]; then
      echo "${step_dir}/huggingface"
    else
      echo "$step_dir"
    fi
  else
    echo "$ckpt_arg"
  fi
}

INDUCTION_INIT_CKPT="${INDUCTION_INIT_CKPT:-}"
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
  INDUCTION_INIT_CKPT="$(resolve_actor_ckpt_arg "$1")"
  shift
fi

if [ -z "$INDUCTION_INIT_CKPT" ]; then
  INDUCTION_INIT_CKPT="$(find_latest_actor_ckpt "$INDUCTION_OUTPUT_DIR" || true)"
fi
if [ -z "$INDUCTION_INIT_CKPT" ]; then
  echo "Unable to locate an induction actor checkpoint under $INDUCTION_OUTPUT_DIR." >&2
  echo "Set INDUCTION_INIT_CKPT explicitly or pass as first argument." >&2
  exit 1
fi

REVERSE_DEDUCTION_OUTPUT_DIR="${REVERSE_DEDUCTION_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/$REVERSE_DEDUCTION_DIR_NAME/$MODEL_ENV}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${PROJECT_ROOT}/${BASE_MODEL_PATH}}"

echo "========================================================================"
echo "qwen2.5-coder-3b | 4-GPU reverse deduction from induction | ${TRAINING_FLAVOR}"
echo "  GPUs: ${GPU_GROUP}"
echo "  induction checkpoint: ${INDUCTION_INIT_CKPT}"
echo "  tokenizer: ${TOKENIZER_PATH}"
echo "  output: ${REVERSE_DEDUCTION_OUTPUT_DIR}"
echo "========================================================================"

exec env \
  TOKENIZER_PATH="$TOKENIZER_PATH" \
  CUDA_VISIBLE_DEVICES="$GPU_GROUP" \
  NUM_GPUS_PER_NODE=4 \
  GPU_ENV="4GPU" \
  MODEL_SELECTOR="$MODEL_SELECTOR" \
  DATASET="$DATASET" \
  SDPO_TRAINING_FLAVOR="full" \
  LORA_PROFILE="" \
  LORA_RANK=0 \
  LORA_ALPHA=0 \
  LORA_ADAPTER_PATH="" \
  MODEL_PATH="$INDUCTION_INIT_CKPT" \
  OUTPUT_DIR="$REVERSE_DEDUCTION_OUTPUT_DIR" \
  SDPO_STAGE1_STAGE_NAME="reverse" \
  SDPO_STAGE1_STAGE_ROLE="deduction" \
  SDPO_STAGE1_OUTPUT_DIR_NAME="$REVERSE_DEDUCTION_DIR_NAME" \
  SDPO_STAGE1_RUN_ID_PREFIX="SDPO-Reverse-DeductionFromInduction" \
  SDPO_STAGE1_MAIN_LOG_PREFIX="SDPO_REVERSE_DEDUCTION_FROM_INDUCTION" \
  SDPO_STAGE1_ROLLOUT_SUFFIX="reverse_deduction_from_induction" \
  SDPO_STAGE1_RAY_STAGE_TAG="rev-ded" \
  bash "${SDPO_DIR}/standard/deduction.sh" "$@"
