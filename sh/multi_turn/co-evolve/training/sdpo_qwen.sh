#!/bin/bash
# Evaluate SDPO checkpoints on co-evolve.
#
# Default models: qwen2.5-coder-3b and qwen3-4b-nothink.
# By default, each model runs full checkpoints only. Add a per-model suffix such
# as qwen3-4b-nothink:lora to run LoRA for that model, or set
# SDPO_EVAL_FLAVOR=both to run both flavors globally.
#
# Override examples:
#   DATASET=bird LIMIT=200 bash sh/multi_turn/co-evolve/training/sdpo_qwen.sh
#   SDPO_EVAL_FLAVOR=full bash sh/multi_turn/co-evolve/training/sdpo_qwen.sh
#   SDPO_EVAL_FLAVOR=lora bash sh/multi_turn/co-evolve/training/sdpo_qwen.sh
#   MODELS='qwen2.5-coder-3b:full,qwen3-4b-nothink:lora' bash sh/multi_turn/co-evolve/training/sdpo_qwen.sh
#   MODELS=qwen3-4b-nothink bash sh/multi_turn/co-evolve/training/sdpo_qwen.sh
#   GPU_GROUPS='0;1;2;3' TP_SIZE=1 bash sh/multi_turn/co-evolve/training/sdpo_qwen.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

VERSION=${VERSION:-co-evolve}
LIMIT=${LIMIT:-200}
K=${K:-16}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
TP_SIZE=${TP_SIZE:-1}
CHUNK_SIZE=${CHUNK_SIZE:-200}
DATASET=${DATASET:-bird}
TRAIN_DATASET=${TRAIN_DATASET:-bird}
MODEL_LIST=${MODEL_SELECTOR:-${MODEL:-${MODELS:-qwen2.5-coder-3b,qwen3-4b-nothink}}}
MODEL_GROUP=${MODEL_GROUP:-small}
GPU_GROUPS=${GPU_GROUPS:-0;1;2;3}
SDPO_EVAL_FLAVOR=${SDPO_EVAL_FLAVOR:-${FLAVOR:-lora}}
AUTO_MERGE=${AUTO_MERGE:-1}
SDPO_CHECKPOINT_BASE=${SDPO_CHECKPOINT_BASE:-${REPO_ROOT}/checkpoints/training/sdpo}
DRY_RUN=${DRY_RUN:-0}

for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
  esac
done

case "$SDPO_EVAL_FLAVOR" in
  model|auto|per-model|full|lora|both|all) ;;
  *)
    echo "Unsupported SDPO_EVAL_FLAVOR=${SDPO_EVAL_FLAVOR}; expected model, full, lora, or both." >&2
    exit 1
    ;;
esac

export VERSION LIMIT K DEBUG DELAY TP_SIZE CHUNK_SIZE DATASET TRAIN_DATASET MODEL_GROUP
export AUTO_MERGE SDPO_CHECKPOINT_BASE
export TTS2_AUTO_RLAUNCH=${TTS2_AUTO_RLAUNCH:-0}
export TTS2_LOCAL_DEBUG=${TTS2_LOCAL_DEBUG:-1}
export LOCAL_DEBUG=${LOCAL_DEBUG:-1}
export GPU_LAUNCHER_MODE=${GPU_LAUNCHER_MODE:-local}
export NO_RLAUNCH=${NO_RLAUNCH:-1}

full_script="${SCRIPT_DIR}/standard/bird_spider_full.sh"
lora_script="${SCRIPT_DIR}/standard/bird_spider_lora.sh"

latest_step() {
  local model_dir="$1"
  if [ -f "${model_dir}/latest_checkpointed_iteration.txt" ]; then
    tr -d '[:space:]' < "${model_dir}/latest_checkpointed_iteration.txt"
    return 0
  fi
  find "${model_dir}" -maxdepth 1 -type d -name 'global_step_*' \
    | sed 's#.*global_step_##' \
    | sort -n \
    | tail -1
}

nearest_step() {
  local model_dir="$1"
  local target="$2"
  find "${model_dir}" -maxdepth 1 -type d -name 'global_step_*' \
    | sed 's#.*global_step_##' \
    | awk -v target="$target" '
      /^[0-9]+$/ {
        diff = $1 - target
        if (diff < 0) diff = -diff
        if (!seen || diff < best_diff || (diff == best_diff && $1 > best_step)) {
          seen = 1
          best_diff = diff
          best_step = $1
        }
      }
      END {
        if (seen) print best_step
      }
    '
}

resolve_steps() {
  local flavor="$1"
  local stage_dir="$2"
  local selector="$3"
  local model_dir="${SDPO_CHECKPOINT_BASE}/${flavor}/${stage_dir}/${TRAIN_DATASET}/${selector}"
  local final
  final="$(latest_step "$model_dir")"
  if [ -z "$final" ]; then
    echo "No checkpoint found under ${model_dir}" >&2
    return 1
  fi
  local half_target=$(( (final + 1) / 2 ))
  local half
  half="$(nearest_step "$model_dir" "$half_target")"
  if [ -z "$half" ]; then
    echo "No half checkpoint found under ${model_dir}" >&2
    return 1
  fi
  echo "${half}|${final}"
}

case_script() {
  case "$1" in
    full) echo "$full_script" ;;
    lora) echo "$lora_script" ;;
    *)
      echo "Unknown flavor: $1" >&2
      return 1
      ;;
  esac
}

run_eval_case() {
  local flavor="$1"
  local stage_dir="$2"
  local point="$3"
  local step="$4"
  local selector="$5"
  local gpu_group="$6"
  local script
  script="$(case_script "$flavor")"

  local suffix="-${stage_dir}-${point}"
  local wrapper_log_dir="${REPO_ROOT}/logs/multi_turn/launcher/sdpo_sweep/${DATASET}"
  mkdir -p "$wrapper_log_dir"
  local wrapper_log="${wrapper_log_dir}/${selector}_${flavor}_${stage_dir}_${point}_s${step}.log"

  if [ "$DRY_RUN" = "1" ]; then
    echo "  ${selector} ${flavor} ${stage_dir} ${point} step=${step} on GPUs ${gpu_group} (dry-run, log: ${wrapper_log})"
    return 0
  fi

  (
    cd "$REPO_ROOT"
    GPU_GROUPS="$gpu_group" \
    STAGE_DIR="$stage_dir" \
    STEP="$step" \
    MODEL_SELECTOR="$selector" \
    MODEL_GROUP="$MODEL_GROUP" \
    DATASET="$DATASET" \
    VERSION="$VERSION" \
    LIMIT="$LIMIT" \
    K="$K" \
    DEBUG="$DEBUG" \
    DELAY="$DELAY" \
    TP_SIZE="$TP_SIZE" \
    CHUNK_SIZE="$CHUNK_SIZE" \
    TRAIN_DATASET="$TRAIN_DATASET" \
    AUTO_MERGE="$AUTO_MERGE" \
    SDPO_CHECKPOINT_BASE="$SDPO_CHECKPOINT_BASE" \
    SDPO_EVAL_TAG_SUFFIX="$suffix" \
    LOG_SUFFIX="${flavor}_${stage_dir}_${point}" \
    TTS2_AUTO_RLAUNCH="$TTS2_AUTO_RLAUNCH" \
    TTS2_LOCAL_DEBUG="$TTS2_LOCAL_DEBUG" \
    LOCAL_DEBUG="$LOCAL_DEBUG" \
    GPU_LAUNCHER_MODE="$GPU_LAUNCHER_MODE" \
    NO_RLAUNCH="$NO_RLAUNCH" \
    bash "$script"
  ) > "$wrapper_log" 2>&1 &

  local pid=$!
  PIDS+=("$pid")
  echo "  ${selector} ${flavor} ${stage_dir} ${point} step=${step} on GPUs ${gpu_group} (PID: ${pid}, log: ${wrapper_log})"
}

IFS=';' read -ra groups <<< "$GPU_GROUPS"
if [ "${#groups[@]}" -eq 0 ]; then
  echo "GPU_GROUPS must contain at least one group, e.g. GPU_GROUPS='0;1;2;3'" >&2
  exit 1
fi

declare -a CASES=()
declare -a PIDS=()

wait_for_wave() {
  if [ "${#PIDS[@]}" -eq 0 ]; then
    return 0
  fi

  local wave_failed=0
  local pid
  for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
      echo "Evaluation process failed: PID ${pid}" >&2
      wave_failed=1
    fi
  done
  PIDS=()
  return "$wave_failed"
}

add_cases_for() {
  local selector="$1"
  local flavor="$2"
  local stage_dir="$3"
  local steps
  steps="$(resolve_steps "$flavor" "$stage_dir" "$selector")"
  local half="${steps%%|*}"
  local final="${steps##*|}"
  CASES+=("${flavor}|${stage_dir}|half|${half}|${selector}")
  CASES+=("${flavor}|${stage_dir}|final|${final}|${selector}")
}

add_cases_for_selector() {
  local selector="$1"
  local flavor_hint="$2"
  local stage_dir="$3"

  case "$SDPO_EVAL_FLAVOR" in
    model|auto|per-model)
      case "$flavor_hint" in
        full|lora)
          add_cases_for "$selector" "$flavor_hint" "$stage_dir"
          ;;
        both|all)
          add_cases_for "$selector" full "$stage_dir"
          add_cases_for "$selector" lora "$stage_dir"
          ;;
        "")
          add_cases_for "$selector" full "$stage_dir"
          ;;
        *)
          echo "Unsupported flavor for model ${selector}: ${flavor_hint}; expected full, lora, or both." >&2
          return 1
          ;;
      esac
      ;;
    *)
      case "$SDPO_EVAL_FLAVOR" in
        full|lora)
          add_cases_for "$selector" "$SDPO_EVAL_FLAVOR" "$stage_dir"
          ;;
        both|all)
          add_cases_for "$selector" full "$stage_dir"
          add_cases_for "$selector" lora "$stage_dir"
          ;;
      esac
      ;;
  esac
}

IFS=',' read -ra selectors <<< "$MODEL_LIST"
declare -a CLEAN_SELECTORS=()
declare -a SELECTOR_FLAVORS=()
for selector in "${selectors[@]}"; do
  selector="${selector#"${selector%%[![:space:]]*}"}"
  selector="${selector%"${selector##*[![:space:]]}"}"
  [ -z "$selector" ] && continue
  flavor_hint=""
  if [[ "$selector" == *:* ]]; then
    flavor_hint="${selector##*:}"
    selector="${selector%%:*}"
  elif [[ "$selector" == *@* ]]; then
    flavor_hint="${selector##*@}"
    selector="${selector%%@*}"
  fi
  CLEAN_SELECTORS+=("$selector")
  SELECTOR_FLAVORS+=("$flavor_hint")
done

for stage_dir in stage1_exec stage2_gt; do
  for i in "${!CLEAN_SELECTORS[@]}"; do
    add_cases_for_selector "${CLEAN_SELECTORS[$i]}" "${SELECTOR_FLAVORS[$i]}" "$stage_dir"
  done
done

display_models=()
for i in "${!CLEAN_SELECTORS[@]}"; do
  display_flavor="${SELECTOR_FLAVORS[$i]}"
  if [ -z "$display_flavor" ]; then
    case "$SDPO_EVAL_FLAVOR" in
      model|auto|per-model) display_flavor="full" ;;
      all) display_flavor="both" ;;
      *) display_flavor="$SDPO_EVAL_FLAVOR" ;;
    esac
  fi
  display_models+=("${CLEAN_SELECTORS[$i]}:${display_flavor}")
done
display_model_list="$(IFS=,; echo "${display_models[*]}")"

echo "========================================================================"
echo "SDPO co-evolve checkpoint sweep"
echo "Dataset: ${DATASET} | Limit: ${LIMIT} | K: ${K} | TP=${TP_SIZE}"
echo "Models: ${display_model_list} | Train dataset: ${TRAIN_DATASET}"
echo "GPU groups: ${GPU_GROUPS}"
echo "Flavor: ${SDPO_EVAL_FLAVOR} | Dry run: ${DRY_RUN}"
echo "Cases: ${#CASES[@]}"
echo "========================================================================"

failed=0
for i in "${!CASES[@]}"; do
  if [ "$i" -gt 0 ] && [ $(( i % ${#groups[@]} )) -eq 0 ]; then
    if ! wait_for_wave; then
      failed=1
    fi
  fi
  IFS='|' read -r flavor stage_dir point step selector <<< "${CASES[$i]}"
  run_eval_case "$flavor" "$stage_dir" "$point" "$step" "$selector" "${groups[$(( i % ${#groups[@]} ))]}"
done

echo ""
if [ "$DRY_RUN" = "1" ]; then
  echo "Dry run complete; no evaluations were launched."
  exit 0
fi

echo "Waiting for final evaluation wave..."
if ! wait_for_wave; then
  failed=1
fi
if [ "$failed" -ne 0 ]; then
  echo "One or more SDPO checkpoint evaluations failed." >&2
  exit 1
fi
echo "All SDPO checkpoint evaluations completed."
