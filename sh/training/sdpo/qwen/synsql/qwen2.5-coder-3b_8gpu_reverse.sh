#!/bin/bash
# qwen2.5-coder-3b: 8-GPU reverse cross-training as 4GPU+4GPU in parallel
set -euo pipefail

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export BAKA_CONDA_ENV="${BAKA_CONDA_ENV:-sqlr2}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET="${DATASET:-synsql}"
export DATASET
source "${SDPO_DIR}/common_config.sh"

MODEL_SELECTOR="qwen2.5-coder-3b"
DATASET="${DATASET:-synsql}"
TRAINING_FLAVOR="full"
RUN_TAG="8gpu_reverse"
GPU_GROUP="${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
REVERSE_INDUCTION_DIR_NAME="${REVERSE_INDUCTION_DIR_NAME:-reverse_induction_from_deduction}"
REVERSE_DEDUCTION_DIR_NAME="${REVERSE_DEDUCTION_DIR_NAME:-reverse_deduction_from_induction}"

IFS=',' read -ra GPU_ARRAY <<< "$GPU_GROUP"
if [ "${#GPU_ARRAY[@]}" -lt 8 ]; then
  echo "qwen2.5-coder-3b_8gpu_reverse.sh expects 8 GPUs for 4+4 reverse training; got CUDA_VISIBLE_DEVICES=${GPU_GROUP}" >&2
  exit 1
fi

INDUCTION_GPU_GROUP="${INDUCTION_GPU_GROUP:-${GPU_ARRAY[0]},${GPU_ARRAY[1]},${GPU_ARRAY[2]},${GPU_ARRAY[3]}}"
DEDUCTION_GPU_GROUP="${DEDUCTION_GPU_GROUP:-${GPU_ARRAY[4]},${GPU_ARRAY[5]},${GPU_ARRAY[6]},${GPU_ARRAY[7]}}"

prepare_run_context "$MODEL_SELECTOR"

DEDUCTION_OUTPUT_DIR="${DEDUCTION_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/${SDPO_STAGE1_OUTPUT_DIR_NAME:-stage1_deduction}/$MODEL_ENV}"
INDUCTION_OUTPUT_DIR="${INDUCTION_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/${SDPO_STAGE2_OUTPUT_DIR_NAME:-stage2_induction}/$MODEL_ENV}"

normalize_reverse_args() {
  local normalized=()
  local arg suffix
  for arg in "$@"; do
    if [[ "$arg" == *latest_checkpointed_iteration.txt/* ]]; then
      suffix="${arg#*latest_checkpointed_iteration.txt/}"
      normalized+=("${arg%%latest_checkpointed_iteration.txt/*}latest_checkpointed_iteration.txt")
      normalized+=("/${suffix}")
    else
      normalized+=("$arg")
    fi
  done
  if [ "${#normalized[@]}" -gt 0 ]; then
    printf '%s\n' "${normalized[@]}"
  fi
}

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

mapfile -t REVERSE_ARGS < <(normalize_reverse_args "$@")
CHECKPOINT_ARGS=()
EXTRA_ARGS=()
for arg in "${REVERSE_ARGS[@]}"; do
  if [ "${#CHECKPOINT_ARGS[@]}" -lt 2 ] && [[ "$arg" != -* ]]; then
    CHECKPOINT_ARGS+=("$arg")
  else
    EXTRA_ARGS+=("$arg")
  fi
done
if [ "${#CHECKPOINT_ARGS[@]}" -gt 0 ]; then
  DEDUCTION_INIT_CKPT="${DEDUCTION_INIT_CKPT:-$(resolve_actor_ckpt_arg "${CHECKPOINT_ARGS[0]}")}"
fi
if [ "${#CHECKPOINT_ARGS[@]}" -gt 1 ]; then
  INDUCTION_INIT_CKPT="${INDUCTION_INIT_CKPT:-$(resolve_actor_ckpt_arg "${CHECKPOINT_ARGS[1]}")}"
fi

DEDUCTION_INIT_CKPT="${DEDUCTION_INIT_CKPT:-}"
INDUCTION_INIT_CKPT="${INDUCTION_INIT_CKPT:-}"
if [ -z "$DEDUCTION_INIT_CKPT" ]; then
  DEDUCTION_INIT_CKPT="$(find_latest_actor_ckpt "$DEDUCTION_OUTPUT_DIR" || true)"
fi
if [ -z "$INDUCTION_INIT_CKPT" ]; then
  INDUCTION_INIT_CKPT="$(find_latest_actor_ckpt "$INDUCTION_OUTPUT_DIR" || true)"
fi
if [ -z "$DEDUCTION_INIT_CKPT" ]; then
  echo "Unable to locate a deduction actor checkpoint under $DEDUCTION_OUTPUT_DIR." >&2
  echo "Set DEDUCTION_INIT_CKPT explicitly or run deduction first." >&2
  exit 1
fi
if [ -z "$INDUCTION_INIT_CKPT" ]; then
  echo "Unable to locate an induction actor checkpoint under $INDUCTION_OUTPUT_DIR." >&2
  echo "Set INDUCTION_INIT_CKPT explicitly or run induction first." >&2
  exit 1
fi

REVERSE_INDUCTION_OUTPUT_DIR="${REVERSE_INDUCTION_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/$REVERSE_INDUCTION_DIR_NAME/$MODEL_ENV}"
REVERSE_DEDUCTION_OUTPUT_DIR="${REVERSE_DEDUCTION_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/$REVERSE_DEDUCTION_DIR_NAME/$MODEL_ENV}"
LOG_DIR_ROOT="${PROJECT_ROOT}/logs/training/sdpo/${TRAINING_FLAVOR}/reverse_cross/launcher/${DATASET}/${MODEL_SELECTOR}"

echo "========================================================================"
echo "qwen2.5-coder-3b | 8-GPU reverse cross SDPO 4+4 | ${TRAINING_FLAVOR}"
echo "  GPUs: ${GPU_GROUP}"
echo "  induction GPUs: ${INDUCTION_GPU_GROUP}"
echo "  deduction GPUs: ${DEDUCTION_GPU_GROUP}"
echo "  deduction checkpoint -> induction: ${DEDUCTION_INIT_CKPT}"
echo "  induction checkpoint -> deduction: ${INDUCTION_INIT_CKPT}"
echo "  direct full training, no LoRA"
echo "========================================================================"

pids=()
labels=()
logs=()

run_reverse_stage() {
  local stage_script="$1" label="$2" stage_gpus="$3" init_ckpt="$4" output_dir="$5"
  shift 5
  local log_file="${LOG_DIR_ROOT}/${RUN_TAG}_${label}.log"
  local env_args=(
    CUDA_VISIBLE_DEVICES="$stage_gpus"
    NUM_GPUS_PER_NODE=4
    GPU_ENV="4GPU"
    MODEL_SELECTOR="$MODEL_SELECTOR"
    DATASET="$DATASET"
    SDPO_TRAINING_FLAVOR="full"
    LORA_PROFILE=""
    LORA_RANK=0
    LORA_ALPHA=0
    LORA_ADAPTER_PATH=""
    MODEL_PATH="$init_ckpt"
    OUTPUT_DIR="$output_dir"
  )

  if [ "$label" = "induction_from_deduction" ]; then
    env_args+=(
      STAGE2_INIT_MODE=stage1
      SDPO_STAGE2_OUTPUT_DIR_NAME="$REVERSE_INDUCTION_DIR_NAME"
      SDPO_STAGE2_RUN_ID_PREFIX="SDPO-Reverse-InductionFromDeduction"
      SDPO_STAGE2_MAIN_LOG_PREFIX="SDPO_REVERSE_INDUCTION_FROM_DEDUCTION"
      SDPO_STAGE2_ROLLOUT_SUFFIX="reverse_induction_from_deduction"
      SDPO_STAGE2_RAY_STAGE_TAG="rev-ind"
    )
  else
    env_args+=(
      SDPO_STAGE1_STAGE_NAME="reverse"
      SDPO_STAGE1_STAGE_ROLE="deduction"
      SDPO_STAGE1_OUTPUT_DIR_NAME="$REVERSE_DEDUCTION_DIR_NAME"
      SDPO_STAGE1_RUN_ID_PREFIX="SDPO-Reverse-DeductionFromInduction"
      SDPO_STAGE1_MAIN_LOG_PREFIX="SDPO_REVERSE_DEDUCTION_FROM_INDUCTION"
      SDPO_STAGE1_ROLLOUT_SUFFIX="reverse_deduction_from_induction"
      SDPO_STAGE1_RAY_STAGE_TAG="rev-ded"
    )
  fi

  mkdir -p "$LOG_DIR_ROOT"

  if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '[%s %s] ' "$RUN_TAG" "$label"
    printf '%q ' env "${env_args[@]}" bash "$stage_script" "$@"
    printf '> %q 2>&1 &\n' "$log_file"
    return 0
  fi

  echo "[${RUN_TAG} ${label}] GPUs ${stage_gpus} starting... log=${log_file}"
  env "${env_args[@]}" bash "$stage_script" "$@" \
  > "$log_file" 2>&1 &
  local pid="$!"
  pids+=("$pid")
  labels+=("$label")
  logs+=("$log_file")
  echo "[${RUN_TAG} ${label}] PID=${pid}"
}

wait_for_stages() {
  local status=0
  local i
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      status=1
      echo "[${RUN_TAG} ${labels[$i]}] FAILED: ${logs[$i]}" >&2
    else
      echo "[${RUN_TAG} ${labels[$i]}] Done."
    fi
  done
  return "$status"
}

run_reverse_stage "${SDPO_DIR}/standard/induction.sh" "induction_from_deduction" "$INDUCTION_GPU_GROUP" "$DEDUCTION_INIT_CKPT" "$REVERSE_INDUCTION_OUTPUT_DIR" "${EXTRA_ARGS[@]}"
run_reverse_stage "${SDPO_DIR}/standard/deduction.sh" "deduction_from_induction" "$DEDUCTION_GPU_GROUP" "$INDUCTION_INIT_CKPT" "$REVERSE_DEDUCTION_OUTPUT_DIR" "${EXTRA_ARGS[@]}"

if [ "${DRY_RUN:-0}" != "1" ]; then
  wait_for_stages
  echo "qwen2.5-coder-3b 8-GPU 4+4 reverse cross training completed!"
else
  echo "qwen2.5-coder-3b 8-GPU 4+4 reverse cross training dry-run complete."
fi
