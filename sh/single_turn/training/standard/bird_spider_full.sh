#!/bin/bash
# Single-turn evaluation for full SDPO checkpoints.
#
# Default: evaluates qwen2.5-coder-3b and qwen3-4b-nothink on BIRD + Spider-dev,
# using TP=2 GPU groups. Full checkpoints are expected under:
#   checkpoints/training/sdpo/full/<stage>/<train_dataset>/<model>/global_step_<step>/actor/huggingface
#
# MODEL_GROUP=small: qwen2.5-coder-3b, qwen3-4b-nothink
# MODEL_GROUP=large: qwen2.5-coder-7b, qwen3-8b-nothink
# Override with MODELS=... or MODEL_SELECTOR=... when needed.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

LIMIT=${LIMIT:-200}
K=${K:-16}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
TP_SIZE=${TP_SIZE:-2}
CHUNK_SIZE=${CHUNK_SIZE:-200}
TRAIN_DATASET=${TRAIN_DATASET:-bird}
STAGE_DIR=${STAGE_DIR:-stage2_gt}
MODEL_GROUP=${MODEL_GROUP:-small}
SDPO_CHECKPOINT_BASE=${SDPO_CHECKPOINT_BASE:-${REPO_ROOT}/checkpoints/training/sdpo}
FULL_CHECKPOINT_ROOT=${FULL_CHECKPOINT_ROOT:-${CHECKPOINT_ROOT:-${SDPO_CHECKPOINT_BASE}/full/${STAGE_DIR}/${TRAIN_DATASET}}}
GPU_GROUPS=${GPU_GROUPS:-0,1;2,3}
DATASET=${DATASET:-}

cd "$REPO_ROOT"
source sh/single_turn/common_config.sh

export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
trap '' HUP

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

resolve_actor_model_dir() {
  local step_dir="$1"
  local candidate
  for candidate in \
    "${step_dir}/actor/huggingface" \
    "${step_dir}/actor" \
    "${step_dir}/huggingface" \
    "${step_dir}"
  do
    if [ -f "${candidate}/config.json" ]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

resolve_full_model() {
  local selector="$1"
  local model_dir="${FULL_CHECKPOINT_ROOT}/${selector}"
  local step
  step="$(latest_step "$model_dir")"
  if [ -z "$step" ]; then
    echo "No full checkpoint step found for ${selector} under ${model_dir}" >&2
    return 1
  fi

  local step_dir="${model_dir}/global_step_${step}"
  local actor_dir
  actor_dir="$(resolve_actor_model_dir "$step_dir" || true)"
  if [ -z "$actor_dir" ]; then
    echo "No HuggingFace actor config found under ${step_dir}" >&2
    return 1
  fi

  echo "${actor_dir}|${selector}-sdpo-full-s${step}|$(enable_thinking_for "$selector")"
}

run_case() {
  local gpu_group="$1"
  local dataset="$2"
  local model_path="$3"
  local model_tag="$4"
  local enable_thinking="$5"
  local output_dir="eval_tmp/single_turn/${LIMIT_PREFIX}${dataset}/${model_tag}"
  local log_dir="logs/single_turn/${LIMIT_PREFIX}${dataset}/${model_tag}"
  if [ -n "${SINGLE_TURN_LOG_SUFFIX:-}" ]; then
    output_dir="${output_dir}/${SINGLE_TURN_LOG_SUFFIX}"
    log_dir="${log_dir}/${SINGLE_TURN_LOG_SUFFIX}"
  fi
  local log_file="${log_dir}/shell.log"

  mkdir -p "$output_dir" "$log_dir"

  read -r -a single_turn_method_argv <<< "${SINGLE_TURN_METHOD_ARGS}"
  local cmd=(
    python src/run.py
    "${single_turn_method_argv[@]}"
    --model "$model_path"
    --model-tag "$model_tag"
    --dataset "$dataset"
    --output "$output_dir"
    --K "$K"
    --tp-size "$TP_SIZE"
    --chunk-size "$CHUNK_SIZE"
    --limit "$LIMIT"
  )
  if [ "${DEBUG}" = "1" ]; then
    cmd+=(--debug)
  fi
  if [ "${EVAL_ONLY:-0}" = "1" ]; then
    cmd+=(--eval-only)
  fi
  if [ -n "${SINGLE_TURN_LOG_SUFFIX:-}" ]; then
    cmd+=(--log-suffix "$SINGLE_TURN_LOG_SUFFIX")
  fi
  if [ -n "$enable_thinking" ]; then
    cmd+=(--enable-thinking "$enable_thinking")
  fi

  (
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
      sleep "$DELAY"
    fi
    cd "$REPO_ROOT"
    CUDA_VISIBLE_DEVICES="$gpu_group" "${cmd[@]}"
  ) > "$log_file" 2>&1 &
  echo "  GPUs ${gpu_group}: ${model_tag} on ${dataset} (PID: $!)"
}

IFS=',' read -ra selectors <<< "$MODEL_LIST"
CASES=()
for selector in "${selectors[@]}"; do
  selector="${selector#"${selector%%[![:space:]]*}"}"
  selector="${selector%"${selector##*[![:space:]]}"}"
  [ -z "$selector" ] && continue
  case_entry="$(resolve_full_model "$selector")"
  CASES+=("$case_entry")
done

IFS=';' read -ra groups <<< "$GPU_GROUPS"
if [ "${#groups[@]}" -lt 1 ]; then
  echo "GPU_GROUPS must contain at least one group, e.g. GPU_GROUPS='0,1;2,3'" >&2
  exit 1
fi

echo "========================================================================"
echo "Single-turn training full eval | TP=${TP_SIZE} | GPU_GROUPS=${GPU_GROUPS}"
echo "Model group: ${MODEL_GROUP}"
echo "Checkpoint root: ${FULL_CHECKPOINT_ROOT}"
echo "Models: ${MODEL_LIST}"
echo "Datasets: ${DATASETS[*]}"
echo "Cases: ${#CASES[@]}"
echo "========================================================================"

for dataset in "${DATASETS[@]}"; do
  echo ""
  echo "Starting ${dataset} full checkpoint evaluation..."
  for i in "${!CASES[@]}"; do
    if [ "$i" -gt 0 ] && [ $(( i % ${#groups[@]} )) -eq 0 ]; then
      wait
    fi
    IFS='|' read -r model_path model_tag enable_thinking <<< "${CASES[$i]}"
    run_case "${groups[$(( i % ${#groups[@]} ))]}" "$dataset" "$model_path" "$model_tag" "$enable_thinking"
  done
  wait
  echo "${dataset} full checkpoint evaluation completed."
done
