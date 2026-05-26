#!/bin/bash
# qwen2.5-coder-3b: 4-GPU induction SDPO
set -euo pipefail

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export BAKA_CONDA_ENV="${BAKA_CONDA_ENV:-sqlr2}"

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
NUM_GPUS="${SDPO_NUM_GPUS_PER_NODE:-4}"
GPU_ENV_NAME="${SDPO_GPU_ENV:-${NUM_GPUS}GPU}"
RUN_TAG="${SDPO_RUN_TAG:-${NUM_GPUS}gpu_induction}"
if [ "$NUM_GPUS" = "8" ]; then
  GPU_GROUP="${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
else
  GPU_GROUP="${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-4,5,6,7}}"
fi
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
echo "qwen2.5-coder-3b | ${NUM_GPUS}-GPU induction SDPO | ${TRAINING_FLAVOR}"
echo "  GPUs: ${GPU_GROUP}"
echo "  induction: execution result -> query, privileged = gold SQL query"
echo "  init model: ${INIT_MODEL_PATH}"
echo "  lr: ${SDPO_LEARNING_RATE:-$LEARNING_RATE}, warmup_steps: ${SDPO_LR_WARMUP_STEPS:-${LR_WARMUP_STEPS:--1}}, topk: ${SDPO_SELF_DISTILLATION_TOPK:-$SELF_DISTILLATION_TOPK}"
echo "  direct full training, no LoRA"
echo "========================================================================"

run_stage() {
  local stage_script="$1" label="$2"
  shift 2
  local log_dir="${PROJECT_ROOT}/logs/training/sdpo/${TRAINING_FLAVOR}/${label}/launcher/${DATASET}/${MODEL_SELECTOR}"
  local log_file="${log_dir}/${RUN_TAG}.log"
  local env_args=(
    CUDA_VISIBLE_DEVICES="$GPU_GROUP"
    NUM_GPUS_PER_NODE="$NUM_GPUS"
    GPU_ENV="$GPU_ENV_NAME"
    MODEL_SELECTOR="$MODEL_SELECTOR"
    DATASET="$DATASET"
    SDPO_TRAINING_FLAVOR="full"
    MODEL_PATH="$INIT_MODEL_PATH"
    SDPO_LEARNING_RATE="${SDPO_LEARNING_RATE:-$LEARNING_RATE}"
    SDPO_LR_WARMUP_STEPS="${SDPO_LR_WARMUP_STEPS:-${LR_WARMUP_STEPS:--1}}"
    SDPO_LR_SCHEDULER_TYPE="${SDPO_LR_SCHEDULER_TYPE:-${LR_SCHEDULER_TYPE:-constant}}"
    SDPO_PPO_MICRO_BATCH_SIZE_PER_GPU="${SDPO_PPO_MICRO_BATCH_SIZE_PER_GPU:-$PPO_MICRO_BATCH_SIZE_PER_GPU}"
    SDPO_SELF_DISTILLATION_TOPK="${SDPO_SELF_DISTILLATION_TOPK:-$SELF_DISTILLATION_TOPK}"
    LORA_PROFILE=""
    LORA_RANK=0
    LORA_ALPHA=0
    LORA_ADAPTER_PATH=""
    STAGE2_INIT_MODE=base
  )
  mkdir -p "$log_dir"
  echo "[${RUN_TAG}] GPUs ${GPU_GROUP} starting... log=${log_file}"
  env "${env_args[@]}" bash "$stage_script" "$@" \
  > "$log_file" 2>&1
  echo "[${RUN_TAG}] Done."
}

run_stage "${SDPO_DIR}/standard/induction.sh" "induction" "$@"

echo "qwen2.5-coder-3b 4-GPU induction completed!"
