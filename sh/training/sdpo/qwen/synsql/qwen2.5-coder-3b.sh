#!/bin/bash
# qwen2.5-coder-3b: 8-GPU SDPO as 4GPU deduction + 4GPU induction in parallel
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
RUN_TAG="8gpu"
GPU_GROUP="${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"

AUTO_MERGE="${AUTO_MERGE:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GRPO_TRAIN_DATASET="${GRPO_TRAIN_DATASET:-synsql}"
GRPO_CHECKPOINT_ROOT="${GRPO_CHECKPOINT_ROOT:-${PROJECT_ROOT}/checkpoints/training/grpo/full/${GRPO_TRAIN_DATASET}/4GPU-qwen2.5-coder-3b-GRPO-BASE-${GRPO_TRAIN_DATASET}}"

has_hf_weights() {
  local model_dir="$1"
  compgen -G "${model_dir}/*.safetensors" >/dev/null && return 0
  compgen -G "${model_dir}/*.bin" >/dev/null && return 0
  [ -f "${model_dir}/model.safetensors.index.json" ] && return 0
  [ -f "${model_dir}/pytorch_model.bin.index.json" ] && return 0
  return 1
}

has_hf_tokenizer() {
  local model_dir="$1"
  [ -f "${model_dir}/tokenizer.json" ] || [ -f "${model_dir}/vocab.json" ]
}

is_merged_hf_model() {
  local model_dir="$1"
  [ -f "${model_dir}/config.json" ] && has_hf_tokenizer "$model_dir" && has_hf_weights "$model_dir"
}

resolve_qwen25_grpo_model() {
  local step="${QWEN25_GRPO_STEP:-}"
  local latest_file="${GRPO_CHECKPOINT_ROOT}/latest_checkpointed_iteration.txt"

  if [ -z "$step" ]; then
    if [ ! -f "$latest_file" ]; then
      echo "Missing qwen2.5 GRPO latest checkpoint file: $latest_file" >&2
      return 1
    fi
    step="$(tr -d '[:space:]' < "$latest_file")"
  fi
  if [ -z "$step" ]; then
    echo "Empty qwen2.5 GRPO checkpoint step: $latest_file" >&2
    return 1
  fi

  local actor_dir="${GRPO_CHECKPOINT_ROOT}/global_step_${step}/actor"
  local merged_dir="${GRPO_CHECKPOINT_ROOT}/global_step_${step}_merged"
  if is_merged_hf_model "$merged_dir"; then
    printf '%s\n' "$merged_dir"
    return 0
  fi

  if [ ! -f "${actor_dir}/fsdp_config.json" ]; then
    echo "Missing qwen2.5 GRPO FSDP actor checkpoint: $actor_dir" >&2
    return 1
  fi
  if [ "$AUTO_MERGE" != "1" ]; then
    echo "Merged qwen2.5 GRPO model missing: $merged_dir" >&2
    echo "Run: $PYTHON_BIN -m verl.model_merger merge --backend fsdp --local_dir $actor_dir --target_dir $merged_dir" >&2
    return 1
  fi

  echo "Merging qwen2.5 GRPO checkpoint: $actor_dir -> $merged_dir" >&2
  (
    cd "$PROJECT_ROOT"
    "$PYTHON_BIN" -m verl.model_merger merge \
      --backend fsdp \
      --local_dir "$actor_dir" \
      --target_dir "$merged_dir"
  ) >&2

  if ! is_merged_hf_model "$merged_dir"; then
    echo "Merged qwen2.5 GRPO model is still incomplete: $merged_dir" >&2
    return 1
  fi
  printf '%s\n' "$merged_dir"
}

INIT_MODEL_PATH="${MODEL_PATH:-$(resolve_qwen25_grpo_model)}"

echo "========================================================================"
echo "qwen2.5-coder-3b | 8-GPU parallel SDPO 4+4 | ${TRAINING_FLAVOR}"
echo "  GPUs: ${GPU_GROUP}"
echo "  deduction: query -> execution result, privileged = gold execution result"
echo "  induction: execution result -> query, privileged = gold SQL query"
echo "  induction init: ${INDUCTION_INIT_MODE:-${STAGE2_INIT_MODE:-base}}"
echo "  init model: ${INIT_MODEL_PATH}"
echo "  direct full training, no LoRA"
echo "========================================================================"

IFS=',' read -ra GPU_ARRAY <<< "$GPU_GROUP"
if [ "${#GPU_ARRAY[@]}" -lt 8 ]; then
  echo "qwen2.5-coder-3b.sh expects 8 GPUs for 4+4 parallel training; got CUDA_VISIBLE_DEVICES=${GPU_GROUP}" >&2
  exit 1
fi

DEDUCTION_GPU_GROUP="${DEDUCTION_GPU_GROUP:-${GPU_ARRAY[0]},${GPU_ARRAY[1]},${GPU_ARRAY[2]},${GPU_ARRAY[3]}}"
INDUCTION_GPU_GROUP="${INDUCTION_GPU_GROUP:-${GPU_ARRAY[4]},${GPU_ARRAY[5]},${GPU_ARRAY[6]},${GPU_ARRAY[7]}}"

pids=()
labels=()
logs=()

run_stage() {
  local stage_script="$1" label="$2" stage_gpus="$3"
  shift 3
  local log_dir="${PROJECT_ROOT}/logs/training/sdpo/${TRAINING_FLAVOR}/deduction_induction/launcher/${DATASET}/${MODEL_SELECTOR}"
  local log_file="${log_dir}/${RUN_TAG}_${label}.log"
  local env_args=(
    CUDA_VISIBLE_DEVICES="$stage_gpus"
    NUM_GPUS_PER_NODE=4
    GPU_ENV="4GPU"
    MODEL_SELECTOR="$MODEL_SELECTOR"
    DATASET="$DATASET"
    SDPO_TRAINING_FLAVOR="full"
    MODEL_PATH="$INIT_MODEL_PATH"
    LORA_PROFILE=""
    LORA_RANK=0
    LORA_ALPHA=0
    LORA_ADAPTER_PATH=""
  )
  if [ "$label" = "induction" ]; then
    env_args+=(STAGE2_INIT_MODE="${INDUCTION_INIT_MODE:-${STAGE2_INIT_MODE:-base}}")
  fi
  mkdir -p "$log_dir"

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

run_stage "${SDPO_DIR}/standard/deduction.sh" "deduction" "$DEDUCTION_GPU_GROUP" "$@"
run_stage "${SDPO_DIR}/standard/induction.sh" "induction" "$INDUCTION_GPU_GROUP" "$@"

if [ "${DRY_RUN:-0}" != "1" ]; then
  wait_for_stages
  echo "qwen2.5-coder-3b 8-GPU 4+4 deduction and induction completed!"
else
  echo "qwen2.5-coder-3b 8-GPU 4+4 deduction and induction dry-run complete."
fi
