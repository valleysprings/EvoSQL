#!/bin/bash
# Merge SDPO LoRA adapters into standalone HuggingFace models for multi-turn evaluation.
#
# Usage:
#   bash sh/training/merge_lora/merge_lora.sh
#   MODEL_GROUP=large bash sh/training/merge_lora/merge_lora.sh
#   MODELS=qwen2.5-coder-3b,qwen3-4b-nothink bash sh/training/merge_lora/merge_lora.sh
#   MODEL_SELECTOR=qwen2.5-coder-3b STEP=200 bash sh/training/merge_lora/merge_lora.sh
#
# MODEL_GROUP=small: qwen2.5-coder-3b, qwen3-4b-nothink
# MODEL_GROUP=large: qwen2.5-coder-7b, qwen3-8b-nothink

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

TRAIN_DATASET=${TRAIN_DATASET:-bird}
STAGE_DIR=${STAGE_DIR:-stage2_gt}
MODEL_GROUP=${MODEL_GROUP:-small}
SDPO_CHECKPOINT_BASE=${SDPO_CHECKPOINT_BASE:-${REPO_ROOT}/checkpoints/training/sdpo}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-${SDPO_CHECKPOINT_BASE}/lora/${STAGE_DIR}/${TRAIN_DATASET}}
MERGED_ROOT=${MERGED_ROOT:-${SDPO_CHECKPOINT_BASE}/merged/lora/${STAGE_DIR}/${TRAIN_DATASET}}
DTYPE=${DTYPE:-bfloat16}
DEVICE_MAP=${DEVICE_MAP:-}
OVERWRITE=${OVERWRITE:-1}

if [ -n "${MODEL_SELECTOR:-${MODEL:-}}" ]; then
  MODEL_LIST="${MODEL_SELECTOR:-$MODEL}"
elif [ -n "${MODELS:-}" ]; then
  MODEL_LIST="$MODELS"
else
  case "$MODEL_GROUP" in
    small) MODEL_LIST="qwen2.5-coder-3b,qwen3-4b-nothink" ;;
    large) MODEL_LIST="qwen2.5-coder-7b,qwen3-8b-nothink" ;;
    *)
      echo "Unknown MODEL_GROUP=${MODEL_GROUP}; expected small or large." >&2
      exit 1
      ;;
  esac
fi

base_model_path() {
  case "$1" in
    qwen2.5-coder-3b) echo "models/qwen2.5-coder-3b" ;;
    qwen2.5-coder-7b) echo "models/qwen2.5-coder-7b" ;;
    qwen3-4b-think|qwen3-4b-nothink) echo "models/qwen3-4b" ;;
    qwen3-8b-think|qwen3-8b-nothink) echo "models/qwen3-8b" ;;
    *)
      echo "Unknown model selector: $1" >&2
      return 1
      ;;
  esac
}

latest_step() {
  local model_dir="$1"
  if [ -n "${STEP:-}" ]; then
    echo "$STEP"
    return 0
  fi
  if [ ! -d "$model_dir" ]; then
    return 0
  fi
  if [ -f "${model_dir}/latest_checkpointed_iteration.txt" ]; then
    tr -d '[:space:]' < "${model_dir}/latest_checkpointed_iteration.txt"
    return 0
  fi
  find "${model_dir}" -maxdepth 1 -type d -name 'global_step_*' \
    | sed 's#.*global_step_##' \
    | sort -n \
    | tail -1
}

merge_one() {
  local selector="$1"
  local model_dir="${CHECKPOINT_ROOT}/${selector}"
  local step
  step="$(latest_step "$model_dir")"
  if [ -z "$step" ]; then
    echo "No checkpoint step found under ${model_dir}" >&2
    return 1
  fi

  local adapter="${model_dir}/global_step_${step}/actor/lora_adapter"
  if [ ! -f "${adapter}/adapter_config.json" ]; then
    echo "LoRA adapter not found: ${adapter}" >&2
    return 1
  fi

  local base
  base="$(base_model_path "$selector")"
  local out="${MERGED_ROOT}/${selector}/global_step_${step}"

  echo "========================================================================"
  echo "Merge LoRA: selector=${selector} step=${step}"
  echo "Base: ${base}"
  echo "Adapter: ${adapter}"
  echo "Output: ${out}"
  echo "========================================================================"

  local args=(
    "${REPO_ROOT}/src/utils/training/merge_lora_adapter.py"
    --base-model "${REPO_ROOT}/${base}"
    --lora-adapter "${adapter}"
    --output-dir "${out}"
    --dtype "${DTYPE}"
  )
  if [ -n "$DEVICE_MAP" ]; then
    args+=(--device-map "$DEVICE_MAP")
  fi
  if [ "$OVERWRITE" = "1" ]; then
    args+=(--overwrite)
  fi

  (
    cd "$REPO_ROOT"
    python "${args[@]}"
  )
}

IFS=',' read -ra selectors <<< "$MODEL_LIST"
echo "Model group: ${MODEL_GROUP}"
echo "Models: ${MODEL_LIST}"
echo "Checkpoint root: ${CHECKPOINT_ROOT}"
echo "Merged root: ${MERGED_ROOT}"
for selector in "${selectors[@]}"; do
  selector="${selector#"${selector%%[![:space:]]*}"}"
  selector="${selector%"${selector##*[![:space:]]}"}"
  [ -z "$selector" ] && continue
  merge_one "$selector"
done
