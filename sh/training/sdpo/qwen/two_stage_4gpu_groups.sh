#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${SDPO_DIR}/../../.." && pwd)"

DATASET="${DATASET:-bird}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-128}"
if [ -z "${LORA_PROFILE+x}" ]; then
  if [ "${LORA_RANK:-0}" -gt 0 ] 2>/dev/null; then
    LORA_PROFILE="lora${LORA_RANK}"
  else
    LORA_PROFILE=""
  fi
fi
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-4}"
GPU_ENV="${GPU_ENV:-4GPU}"
GROUP="${GROUP:-all}"
ENTRY_STAGE="${ENTRY_STAGE:-two_stage}"
RUN_TAG="${RUN_TAG:-${GPU_ENV}_$(date +"%Y%m%d_%H%M%S")}"
RUN_ID="${RUN_ID:-SDPO-${ENTRY_STAGE}-${DATASET}}"
if [ -z "${SDPO_CHECKPOINT_FLAVOR:-}" ]; then
  if [ "${LORA_RANK:-0}" -gt 0 ] 2>/dev/null || [ -n "${LORA_ADAPTER_PATH:-}" ]; then
    SDPO_CHECKPOINT_FLAVOR="lora"
  else
    SDPO_CHECKPOINT_FLAVOR="full"
  fi
fi
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${SDPO_CHECKPOINT_ROOT:-${OUTPUT_ROOT:-${PROJECT_ROOT}/checkpoints/training/sdpo/${SDPO_CHECKPOINT_FLAVOR}}}}"
SDPO_CHECKPOINT_ROOT="$CHECKPOINT_ROOT"
SDPO_LOG_FLAVOR="${SDPO_LOG_FLAVOR:-$SDPO_CHECKPOINT_FLAVOR}"
SDPO_LOG_STAGE="${SDPO_LOG_STAGE:-$ENTRY_STAGE}"
LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs/training/sdpo/${SDPO_LOG_FLAVOR}/${SDPO_LOG_STAGE}/${RUN_TAG}}"
LAUNCHER_DIR="${LAUNCHER_DIR:-${LOG_ROOT}/launcher}"
THROUGHPUT_PROFILE="${THROUGHPUT_PROFILE:-fast}"
THROUGHPUT_MAX_STEPS="${THROUGHPUT_MAX_STEPS:-}"
FAST_BYPASS_ROLLOUT_LOGPROBS="${FAST_BYPASS_ROLLOUT_LOGPROBS:-0}"

SMALL_SPECS=(
  "qwen2.5-coder-3b=0,1,2,3"
  "qwen3-4b-nothink=4,5,6,7"
)

LARGE_SPECS=(
  "qwen2.5-coder-7b=0,1,2,3"
  "qwen3-8b-nothink=4,5,6,7"
)

EXTRA_ARGS=("$@")

mkdir -p "$CHECKPOINT_ROOT" "$LOG_ROOT" "$LAUNCHER_DIR"
DRIVER_LOG="${LAUNCHER_DIR}/${RUN_TAG}.driver.log"

profile_enabled() {
case "$THROUGHPUT_PROFILE" in
    ""|off|none|baseline|false|0)
      return 1
      ;;
    fast|aggressive)
      return 0
      ;;
    *)
      echo "Unsupported THROUGHPUT_PROFILE=${THROUGHPUT_PROFILE}; expected fast, aggressive, or off." >&2
      exit 1
      ;;
  esac
}

entry_script_for_stage() {
  case "$ENTRY_STAGE" in
    stage1|stage2|two_stage)
      echo "${SCRIPT_DIR}/${ENTRY_STAGE}/$1.sh"
      ;;
    *)
      echo "Unsupported ENTRY_STAGE=${ENTRY_STAGE}; expected stage1, stage2, or two_stage." >&2
      exit 1
      ;;
  esac
}

throughput_profile_for_group() {
  local group_name="$1"
  if ! profile_enabled; then
    echo ""
    return 0
  fi
  echo "4gpu_${group_name}_${THROUGHPUT_PROFILE}"
}

build_extra_args() {
  EXTRA_PROFILE_ARGS=()

  if [ -n "$THROUGHPUT_MAX_STEPS" ]; then
    EXTRA_PROFILE_ARGS+=("trainer.total_training_steps=${THROUGHPUT_MAX_STEPS}")
  fi

  if [ "$FAST_BYPASS_ROLLOUT_LOGPROBS" = "1" ]; then
    EXTRA_PROFILE_ARGS+=("algorithm.rollout_correction.bypass_mode=true")
  fi
}

sync_previous_wandb_once() {
  if [ "${WANDB_SYNC_PREVIOUS_ON_LAUNCH:-1}" != "1" ]; then
    return 0
  fi

  local sync_log="${LAUNCHER_DIR}/${RUN_TAG}.wandb_previous_sync.log"
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "DRY_RUN: would sync previous W&B offline runs via sh/aux/wandb_sync_previous.sh" | tee -a "$DRIVER_LOG"
    return 0
  fi

  if [ "${WANDB_SYNC_PREVIOUS_BACKGROUND:-1}" = "1" ]; then
    (
      cd "$PROJECT_ROOT"
      PROJECT_ROOT="$PROJECT_ROOT" bash sh/aux/wandb_sync_previous.sh
    ) >> "$sync_log" 2>&1 &
    echo "[$(date --iso-8601=seconds)] W&B previous-run sync started pid=$! log=${sync_log}" | tee -a "$DRIVER_LOG"
  else
    echo "[$(date --iso-8601=seconds)] W&B previous-run sync started log=${sync_log}" | tee -a "$DRIVER_LOG"
    if (
      cd "$PROJECT_ROOT"
      PROJECT_ROOT="$PROJECT_ROOT" bash sh/aux/wandb_sync_previous.sh
    ) >> "$sync_log" 2>&1; then
      echo "[$(date --iso-8601=seconds)] W&B previous-run sync done log=${sync_log}" | tee -a "$DRIVER_LOG"
    else
      echo "[$(date --iso-8601=seconds)] W&B previous-run sync failed log=${sync_log}" | tee -a "$DRIVER_LOG"
    fi
  fi
}

launch_model() {
  local group_name="$1"
  local model="$2"
  local gpus="$3"

  local stage1_dir="${CHECKPOINT_ROOT}/stage1_exec/${DATASET}/${model}"
  local stage2_dir="${CHECKPOINT_ROOT}/stage2_gt/${DATASET}/${model}"
  local output_dir
  local log_dir="${LOG_ROOT}/${model}"
  local child_log="${LAUNCHER_DIR}/${RUN_TAG}_${group_name}_${model}.log"
  local sdpo_throughput_profile
  local entry_script
  local env_cmd

  case "$ENTRY_STAGE" in
    stage1) output_dir="$stage1_dir" ;;
    stage2) output_dir="$stage2_dir" ;;
    two_stage) output_dir="" ;;
    *)
      echo "Unsupported ENTRY_STAGE=${ENTRY_STAGE}; expected stage1, stage2, or two_stage." >&2
      exit 1
      ;;
  esac
  entry_script="$(entry_script_for_stage "$model")"

  mkdir -p "$stage1_dir" "$stage2_dir" "$log_dir"
  echo "[$(date --iso-8601=seconds)] launch entry_stage=${ENTRY_STAGE} group=${group_name} model=${model} gpus=${gpus}" | tee -a "$DRIVER_LOG"

  build_extra_args
  sdpo_throughput_profile="$(throughput_profile_for_group "$group_name")"
  if profile_enabled; then
    echo "profiles model=${model} lora=${LORA_PROFILE} throughput=${sdpo_throughput_profile} extra_args=${EXTRA_PROFILE_ARGS[*]:-}" | tee -a "$DRIVER_LOG"
  else
    echo "profiles model=${model} lora=${LORA_PROFILE} throughput=none extra_args=${EXTRA_PROFILE_ARGS[*]:-}" | tee -a "$DRIVER_LOG"
  fi

  env_cmd=(
    env
    CUDA_VISIBLE_DEVICES="$gpus" \
    NUM_GPUS_PER_NODE="$NUM_GPUS_PER_NODE" \
    GPU_ENV="$GPU_ENV" \
    DATASET="$DATASET" \
    MODEL_SELECTOR="$model" \
    MODELS= \
    LORA_PROFILE="$LORA_PROFILE" \
    LORA_RANK="$LORA_RANK" \
    LORA_ALPHA="$LORA_ALPHA" \
    SDPO_CHECKPOINT_FLAVOR="$SDPO_CHECKPOINT_FLAVOR" \
    SDPO_CHECKPOINT_ROOT="$SDPO_CHECKPOINT_ROOT" \
    SDPO_LOG_FLAVOR="$SDPO_LOG_FLAVOR" \
    SDPO_LOG_STAGE="$SDPO_LOG_STAGE" \
    SDPO_THROUGHPUT_PROFILE="$sdpo_throughput_profile" \
    RUN_TAG="$RUN_TAG" \
    RUN_ID="$RUN_ID" \
    STAGE1_OUTPUT_DIR="$stage1_dir" \
    STAGE2_OUTPUT_DIR="$stage2_dir" \
    OUTPUT_DIR="$output_dir" \
    STAGE2_INIT_MODE="${STAGE2_INIT_MODE:-stage1}" \
    LOG_DIR="$log_dir" \
    DRY_RUN="${DRY_RUN:-0}" \
    PYTHONUNBUFFERED=1
  )

  "${env_cmd[@]}" \
    bash "$entry_script" trainer.resume_mode=disable "${EXTRA_PROFILE_ARGS[@]}" "${EXTRA_ARGS[@]}" > "$child_log" 2>&1 &

  local pid="$!"
  pids+=("$pid")
  labels+=("$model")
  logs+=("$child_log")
  echo "PID=${pid} model=${model} log=${child_log}" | tee -a "$DRIVER_LOG"
}

run_group() {
  local group_name="$1"
  shift
  local specs=("$@")

  pids=()
  labels=()
  logs=()

  {
    echo "========================================================================"
    echo "[$(date --iso-8601=seconds)] START entry_stage=${ENTRY_STAGE} group=${group_name} run_tag=${RUN_TAG}"
    echo "dataset=${DATASET} lora_profile=${LORA_PROFILE} lora=${LORA_RANK}/${LORA_ALPHA} gpus_per_model=${NUM_GPUS_PER_NODE}"
    if [ "$ENTRY_STAGE" = "stage2" ]; then
      echo "stage2_init_mode=${STAGE2_INIT_MODE:-stage1}"
    fi
    echo "throughput_level=${THROUGHPUT_PROFILE} max_steps=${THROUGHPUT_MAX_STEPS:-full}"
    echo "checkpoint_flavor=${SDPO_CHECKPOINT_FLAVOR}"
    echo "checkpoint_root=${CHECKPOINT_ROOT}"
    echo "log_flavor=${SDPO_LOG_FLAVOR}"
    echo "log_stage=${SDPO_LOG_STAGE}"
    echo "log_root=${LOG_ROOT}"
    echo "launcher_dir=${LAUNCHER_DIR}"
    echo "========================================================================"
  } | tee -a "$DRIVER_LOG"

  local spec model gpus
  for spec in "${specs[@]}"; do
    model="${spec%%=*}"
    gpus="${spec#*=}"
    launch_model "$group_name" "$model" "$gpus"
  done

  local status=0
  local i
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[$(date --iso-8601=seconds)] DONE group=${group_name} model=${labels[$i]} log=${logs[$i]}" | tee -a "$DRIVER_LOG"
    else
      status=1
      echo "[$(date --iso-8601=seconds)] FAILED group=${group_name} model=${labels[$i]} log=${logs[$i]}" | tee -a "$DRIVER_LOG"
    fi
  done
  return "$status"
}

sync_previous_wandb_once

overall=0
case "$GROUP" in
  small)
    run_group small "${SMALL_SPECS[@]}" || overall=1
    ;;
  large)
    run_group large "${LARGE_SPECS[@]}" || overall=1
    ;;
  all)
    if run_group small "${SMALL_SPECS[@]}"; then
      run_group large "${LARGE_SPECS[@]}" || overall=1
    else
      overall=1
      echo "[$(date --iso-8601=seconds)] SKIP group=large because group=small failed" | tee -a "$DRIVER_LOG"
    fi
    ;;
  *)
    echo "Unsupported GROUP=${GROUP}; expected small, large, or all." >&2
    exit 1
    ;;
esac

echo "[$(date --iso-8601=seconds)] ALL_DONE status=${overall} run_tag=${RUN_TAG}" | tee -a "$DRIVER_LOG"
exit "$overall"
