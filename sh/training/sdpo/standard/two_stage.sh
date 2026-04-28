#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

run_single_model() {
  local selector="$1"
  shift

  prepare_run_context "$selector"

  local stage1_output_dir="${STAGE1_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/stage1_exec/$DATASET/$MODEL_ENV}"
  local stage2_output_dir="${STAGE2_OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/stage2_gt/$DATASET/$MODEL_ENV}"
  local log_base="${PROJECT_ROOT}/logs/training/sdpo/${SDPO_LOG_FLAVOR:-$SDPO_CHECKPOINT_FLAVOR}"
  local run_tag_suffix=""
  if [ -n "${RUN_TAG:-}" ]; then
    run_tag_suffix="/${RUN_TAG}"
  fi
  local stage1_log_root="${SDPO_STAGE1_LOG_ROOT:-${log_base}/stage1${run_tag_suffix}}"
  local stage2_log_root="${SDPO_STAGE2_LOG_ROOT:-${log_base}/stage2${run_tag_suffix}}"
  local stage1_log_dir="${STAGE1_LOG_DIR:-${stage1_log_root}/${MODEL_ENV}}"
  local stage2_log_dir="${STAGE2_LOG_DIR:-${stage2_log_root}/${MODEL_ENV}}"

  echo "========================================================================"
  echo "Two-stage SDPO | model=${MODEL_ENV} | dataset=${DATASET}"
  echo "Stage1 logs: ${stage1_log_dir}"
  echo "Stage2 logs: ${stage2_log_dir}"
  echo "========================================================================"

  if [ "$DELAY" -gt 0 ] 2>/dev/null; then
    sleep "$DELAY"
  fi

  MODEL_SELECTOR="$selector" \
  DATASET="$DATASET" \
  OUTPUT_DIR="$stage1_output_dir" \
  LOG_DIR="$stage1_log_dir" \
  SDPO_LOG_STAGE=stage1 \
  SDPO_LOG_ROOT="$stage1_log_root" \
  RUN_ASYNC=0 \
  bash "${SCRIPT_DIR}/stage1.sh" "$@"

  local lora_enabled=0
  if [ "${LORA_RANK:-0}" -gt 0 ] 2>/dev/null || [ -n "${LORA_ADAPTER_PATH:-}" ]; then
    lora_enabled=1
  fi

  if [ "$lora_enabled" -eq 1 ]; then
    local stage2_lora_adapter_path="${LORA_ADAPTER_PATH:-}"
    if [ -z "$stage2_lora_adapter_path" ]; then
      stage2_lora_adapter_path=$(find_latest_lora_adapter "$stage1_output_dir" || true)
    fi
    if [ -z "$stage2_lora_adapter_path" ]; then
      echo "Unable to locate a stage1 LoRA adapter under $stage1_output_dir." >&2
      exit 1
    fi

    MODEL_PATH="${MODEL_PATH_STAGE2:-$BASE_MODEL_PATH}" \
    LORA_ADAPTER_PATH="$stage2_lora_adapter_path" \
    MODEL_SELECTOR="$selector" \
    DATASET="$DATASET" \
    STAGE1_OUTPUT_DIR="$stage1_output_dir" \
    OUTPUT_DIR="$stage2_output_dir" \
    LOG_DIR="$stage2_log_dir" \
    SDPO_LOG_STAGE=stage2 \
    SDPO_LOG_ROOT="$stage2_log_root" \
    RUN_ASYNC=0 \
    bash "${SCRIPT_DIR}/stage2.sh" "$@"
  else
    local stage2_model_path=${MODEL_PATH_STAGE2:-}
    if [ -z "$stage2_model_path" ]; then
      stage2_model_path=$(find_latest_actor_ckpt "$stage1_output_dir" || true)
    fi
    if [ -z "$stage2_model_path" ]; then
      echo "Unable to locate a stage1 actor checkpoint under $stage1_output_dir." >&2
      exit 1
    fi

    MODEL_PATH="$stage2_model_path" \
    MODEL_SELECTOR="$selector" \
    DATASET="$DATASET" \
    STAGE1_OUTPUT_DIR="$stage1_output_dir" \
    OUTPUT_DIR="$stage2_output_dir" \
    LOG_DIR="$stage2_log_dir" \
    SDPO_LOG_STAGE=stage2 \
    SDPO_LOG_ROOT="$stage2_log_root" \
    RUN_ASYNC=0 \
    bash "${SCRIPT_DIR}/stage2.sh" "$@"
  fi
}

ensure_training_runtime
ensure_seed_dataset

mapfile -t REQUESTED_MODELS < <(get_requested_model_selectors)
if [ "${#REQUESTED_MODELS[@]}" -ne 1 ]; then
  echo "standard/two_stage.sh expects exactly one model." >&2
  echo "Set MODEL_SELECTOR=<model>; for qwen 4-model orchestration use sh/training/sdpo/qwen/two_stage.sh" >&2
  exit 1
fi

run_single_model "${REQUESTED_MODELS[0]}" "$@"
