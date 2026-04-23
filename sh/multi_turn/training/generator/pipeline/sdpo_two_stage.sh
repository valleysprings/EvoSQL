#!/bin/bash
set -euo pipefail

MODEL_ENV=${MODEL_ENV:-qwen3-4b}
DATASET=${DATASET:-synsql}
DATA_DIR_PATH=${DATA_DIR_PATH:-data/multi_turn/generator/sdpo/seed/$DATASET}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-models/$MODEL_ENV}
STAGE1_OUTPUT_DIR=${STAGE1_OUTPUT_DIR:-checkpoints/multi_turn/generator/sdpo/two_stage/stage1_exec/$DATASET/$MODEL_ENV}
STAGE2_OUTPUT_DIR=${STAGE2_OUTPUT_DIR:-checkpoints/multi_turn/generator/sdpo/two_stage/stage2_gt/$DATASET/$MODEL_ENV}

find_latest_actor_ckpt() {
  local root="$1"
  local latest_step
  latest_step=$(find "$root" -maxdepth 1 -type d -name 'global_step_*' | sort -V | tail -n 1)
  if [ -z "$latest_step" ]; then
    return 1
  fi
  if [ -d "$latest_step/actor/huggingface" ]; then
    printf '%s\n' "$latest_step/actor/huggingface"
    return 0
  fi
  printf '%s\n' "$latest_step"
}

MODEL_PATH="$BASE_MODEL_PATH" \
DATA_DIR_PATH="$DATA_DIR_PATH" \
OUTPUT_DIR="$STAGE1_OUTPUT_DIR" \
RUN_ASYNC=0 \
bash sh/multi_turn/training/generator/pipeline/sdpo_exec_stage.sh "$@"

STAGE2_MODEL_PATH=${STAGE2_MODEL_PATH:-}
if [ -z "$STAGE2_MODEL_PATH" ]; then
  STAGE2_MODEL_PATH=$(find_latest_actor_ckpt "$STAGE1_OUTPUT_DIR" || true)
fi

if [ -z "$STAGE2_MODEL_PATH" ]; then
  echo "Unable to locate a stage1 actor checkpoint under $STAGE1_OUTPUT_DIR. Set STAGE2_MODEL_PATH explicitly." >&2
  exit 1
fi

MODEL_PATH="$STAGE2_MODEL_PATH" \
DATA_DIR_PATH="$DATA_DIR_PATH" \
OUTPUT_DIR="$STAGE2_OUTPUT_DIR" \
RUN_ASYNC=0 \
bash sh/multi_turn/training/generator/pipeline/sdpo_gt_stage.sh "$@"
