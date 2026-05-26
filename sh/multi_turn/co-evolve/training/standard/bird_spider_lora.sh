#!/bin/bash
# Multi-turn co-evolve evaluation for merged SDPO LoRA checkpoints.
#
# Default: evaluates qwen2.5-coder-3b and qwen3-4b-nothink on BIRD + Spider-dev,
# using TP=2 GPU groups. Missing merged models are created automatically.
#
# MODEL_GROUP=small: qwen2.5-coder-3b, qwen3-4b-nothink
# MODEL_GROUP=large: qwen2.5-coder-7b, qwen3-8b-nothink
# Override with MODELS=... or MODEL_SELECTOR=... when needed.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"

VERSION=${VERSION:-co-evolve}
LIMIT=${LIMIT:-200}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
TP_SIZE=${TP_SIZE:-2}
TRAIN_DATASET=${TRAIN_DATASET:-bird}
STAGE_DIR=${STAGE_DIR:-stage2_gt}
MODEL_GROUP=${MODEL_GROUP:-small}
SDPO_CHECKPOINT_BASE=${SDPO_CHECKPOINT_BASE:-${REPO_ROOT}/checkpoints/training/sdpo}
LORA_CHECKPOINT_ROOT=${LORA_CHECKPOINT_ROOT:-${SDPO_CHECKPOINT_BASE}/lora/${TRAIN_DATASET}/${STAGE_DIR}}
GPU_GROUPS=${GPU_GROUPS:-0,1;2,3}
AUTO_MERGE=${AUTO_MERGE:-1}
DATASET=${DATASET:-}

source "${SCRIPT_DIR}/../../../common_config.sh"

LOG_VERSION="${RUN_LABEL}"
if [ -z "${RUN_FAMILY:-}" ]; then
  if [ "${VERSION_CANONICAL:-$VERSION}" = "self-evolve" ]; then
    RUN_FAMILY="Self-evolve"
  else
    RUN_FAMILY="Co-evolve"
  fi
fi

if [ -n "$DATASET" ]; then
  DATASETS=("$DATASET")
else
  DATASETS=("bird" "spider-dev")
fi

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

enable_thinking_for() {
  case "$1" in
    qwen3-*-think) echo "true" ;;
    qwen3-*-nothink) echo "false" ;;
    *) echo "" ;;
  esac
}

format_model_tag() {
  local tag="$1"
  if [ -n "${SDPO_EVAL_TAG_PREFIX:-}" ]; then
    tag="${SDPO_EVAL_TAG_PREFIX}${tag}"
  fi
  if [ -n "${SDPO_EVAL_TAG_SUFFIX:-}" ]; then
    tag="${tag}${SDPO_EVAL_TAG_SUFFIX}"
  fi
  echo "$tag"
}

base_model_for() {
  case "$1" in
    qwen3-4b|qwen3-4b-nothink|qwen3-4b-think) echo "models/qwen3-4b" ;;
    *) echo "models/$1" ;;
  esac
}

resolve_lora_model() {
  local selector="$1"
  local step
  step="$(latest_step "${LORA_CHECKPOINT_ROOT}/${selector}")"
  if [ -z "$step" ]; then
    echo "No LoRA checkpoint step found for ${selector}" >&2
    return 1
  fi

  local step_dir="${LORA_CHECKPOINT_ROOT}/${selector}/global_step_${step}"
  local merged="${step_dir}_merged"
  if [ ! -f "${merged}/config.json" ]; then
    if [ "$AUTO_MERGE" = "1" ]; then
      local adapter_dir="${step_dir}/actor/lora_adapter"
      local base_model
      base_model="$(base_model_for "$selector")"
      python "${REPO_ROOT}/src/utils/training/merge_lora_adapter.py" \
        --base-model "$base_model" \
        --lora-adapter "$adapter_dir" \
        --output-dir "$merged" \
        --overwrite >&2
    else
      echo "Merged LoRA model missing: ${merged}" >&2
      echo "Run: python ${REPO_ROOT}/src/utils/training/merge_lora_adapter.py --base-model $(base_model_for "$selector") --lora-adapter ${step_dir}/actor/lora_adapter --output-dir ${merged} --overwrite" >&2
      return 1
    fi
  fi
  echo "${merged}|$(format_model_tag "${selector}-sdpo-lora-s${step}")|$(enable_thinking_for "$selector")"
}

target_script_for_dataset() {
  case "$1" in
    bird) echo "${SCRIPT_DIR}/../../../standard/bird.sh" ;;
    spider-dev) echo "${SCRIPT_DIR}/../../../standard/spider-dev.sh" ;;
    spider-test) echo "${SCRIPT_DIR}/../../../standard/spider-test.sh" ;;
    *)
      echo "Unknown dataset: $1" >&2
      return 1
      ;;
  esac
}

run_case() {
  local gpu_group="$1"
  local dataset="$2"
  local model_path="$3"
  local model_tag="$4"
  local enable_thinking="$5"
  local target_script="$6"
  local log_dir="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${dataset}/${model_tag}"
  mkdir -p "$log_dir"

  (
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
      sleep "$DELAY"
    fi
    cd "$REPO_ROOT"
    CUDA_VISIBLE_DEVICES="$gpu_group" \
    TP_SIZE="$TP_SIZE" \
    CHUNK_SIZE="$CHUNK_SIZE" \
    VERSION="$VERSION" \
    LIMIT="$LIMIT" \
    RESUME="$RESUME" \
    DEBUG="$DEBUG" \
    PROMPT_STYLE="$PROMPT_STYLE" \
    TTS2_AUTO_RLAUNCH="${TTS2_AUTO_RLAUNCH:-0}" \
    TTS2_LOCAL_DEBUG="${TTS2_LOCAL_DEBUG:-1}" \
    LOCAL_DEBUG="${LOCAL_DEBUG:-1}" \
    GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}" \
    NO_RLAUNCH="${NO_RLAUNCH:-1}" \
    ENABLE_THINKING="$enable_thinking" \
    bash "$target_script" "$model_path" "$model_tag"
  ) > "${log_dir}/shell.log" 2>&1 &
  echo "  GPUs ${gpu_group}: ${model_tag} on ${dataset} (PID: $!)"
}

IFS=',' read -ra selectors <<< "$MODEL_LIST"
CASES=()
for selector in "${selectors[@]}"; do
  selector="${selector#"${selector%%[![:space:]]*}"}"
  selector="${selector%"${selector##*[![:space:]]}"}"
  [ -z "$selector" ] && continue
  case_entry="$(resolve_lora_model "$selector")"
  CASES+=("$case_entry")
done

IFS=';' read -ra groups <<< "$GPU_GROUPS"
if [ "${#groups[@]}" -lt 1 ]; then
  echo "GPU_GROUPS must contain at least one group, e.g. GPU_GROUPS='0,1;2,3'" >&2
  exit 1
fi

echo "========================================================================"
echo "${RUN_FAMILY} training LoRA eval | TP=${TP_SIZE} | GPU_GROUPS=${GPU_GROUPS}"
echo "Model group: ${MODEL_GROUP}"
echo "Models: ${MODEL_LIST}"
echo "LoRA checkpoint root: ${LORA_CHECKPOINT_ROOT}"
echo "Merged checkpoints: global_step_<step>_merged beside each checkpoint step"
echo "Datasets: ${DATASETS[*]}"
echo "Cases: ${#CASES[@]}"
echo "========================================================================"

for dataset in "${DATASETS[@]}"; do
  target_script="$(target_script_for_dataset "$dataset")"
  echo ""
  echo "Starting ${dataset} LoRA checkpoint evaluation..."
  for i in "${!CASES[@]}"; do
    if [ "$i" -gt 0 ] && [ $(( i % ${#groups[@]} )) -eq 0 ]; then
      wait
    fi
    IFS='|' read -r model_path model_tag enable_thinking <<< "${CASES[$i]}"
    run_case "${groups[$(( i % ${#groups[@]} ))]}" "$dataset" "$model_path" "$model_tag" "$enable_thinking" "$target_script"
  done
  wait
  echo "${dataset} LoRA checkpoint evaluation completed."
done
