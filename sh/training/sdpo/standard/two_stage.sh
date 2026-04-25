#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

run_single_model() {
  local selector="$1"
  shift

  prepare_run_context "$selector"

  local stage1_output_dir="${STAGE1_OUTPUT_DIR:-checkpoints/training/sdpo/stage1_exec/$DATASET/$MODEL_ENV}"
  local stage2_output_dir="${STAGE2_OUTPUT_DIR:-checkpoints/training/sdpo/stage2_gt/$DATASET/$MODEL_ENV}"

  echo "========================================================================"
  echo "Two-stage SDPO | model=${MODEL_ENV} | dataset=${DATASET}"
  echo "========================================================================"

  if [ "$DELAY" -gt 0 ] 2>/dev/null; then
    sleep "$DELAY"
  fi

  MODEL_SELECTOR="$selector" \
  DATASET="$DATASET" \
  OUTPUT_DIR="$stage1_output_dir" \
  RUN_ASYNC=0 \
  bash "${SCRIPT_DIR}/stage1.sh" "$@"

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
  RUN_ASYNC=0 \
  bash "${SCRIPT_DIR}/stage2.sh" "$@"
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
