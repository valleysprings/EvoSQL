#!/bin/bash
# qwen3-4b-nothink: 4-GPU reverse induction (from deduction checkpoint)
set -euo pipefail

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export BAKA_CONDA_ENV="${BAKA_CONDA_ENV:-sqlr2}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET="${DATASET:-synsql}"
export DATASET
source "${SDPO_DIR}/common_config.sh"

MODEL_SELECTOR="qwen3-4b-nothink"
DATASET="${DATASET:-synsql}"
TRAINING_FLAVOR="full"
GPU_GROUP="${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
REVERSE_INDUCTION_DIR_NAME="${REVERSE_INDUCTION_DIR_NAME:-reverse_induction_from_deduction}"

prepare_run_context "$MODEL_SELECTOR"

DEDUCTION_OUTPUT_DIR="${DEDUCTION_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/${SDPO_STAGE1_OUTPUT_DIR_NAME:-stage1_deduction}/$MODEL_ENV}"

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

DEDUCTION_INIT_CKPT="${DEDUCTION_INIT_CKPT:-}"
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
  DEDUCTION_INIT_CKPT="$(resolve_actor_ckpt_arg "$1")"
  shift
fi

if [ -z "$DEDUCTION_INIT_CKPT" ]; then
  DEDUCTION_INIT_CKPT="$(find_latest_actor_ckpt "$DEDUCTION_OUTPUT_DIR" || true)"
fi
if [ -z "$DEDUCTION_INIT_CKPT" ]; then
  echo "Unable to locate a deduction actor checkpoint under $DEDUCTION_OUTPUT_DIR." >&2
  echo "Set DEDUCTION_INIT_CKPT explicitly or pass as first argument." >&2
  exit 1
fi

REVERSE_INDUCTION_OUTPUT_DIR="${REVERSE_INDUCTION_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/$REVERSE_INDUCTION_DIR_NAME/$MODEL_ENV}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${PROJECT_ROOT}/${BASE_MODEL_PATH}}"

echo "========================================================================"
echo "qwen3-4b-nothink | 4-GPU reverse induction from deduction | ${TRAINING_FLAVOR}"
echo "  GPUs: ${GPU_GROUP}"
echo "  deduction checkpoint: ${DEDUCTION_INIT_CKPT}"
echo "  tokenizer: ${TOKENIZER_PATH}"
echo "  output: ${REVERSE_INDUCTION_OUTPUT_DIR}"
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
  MODEL_PATH="$DEDUCTION_INIT_CKPT" \
  OUTPUT_DIR="$REVERSE_INDUCTION_OUTPUT_DIR" \
  STAGE2_INIT_MODE=stage1 \
  SDPO_STAGE2_OUTPUT_DIR_NAME="$REVERSE_INDUCTION_DIR_NAME" \
  SDPO_STAGE2_RUN_ID_PREFIX="SDPO-Reverse-InductionFromDeduction" \
  SDPO_STAGE2_MAIN_LOG_PREFIX="SDPO_REVERSE_INDUCTION_FROM_DEDUCTION" \
  SDPO_STAGE2_ROLLOUT_SUFFIX="reverse_induction_from_deduction" \
  SDPO_STAGE2_RAY_STAGE_TAG="rev-ind" \
  bash "${SDPO_DIR}/standard/induction.sh" "$@"
