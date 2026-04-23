#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATASET=${DATASET:-synsql}
DELAY=${DELAY:-0}

MODELS=(
  "models/qwen2.5-coder-3b|qwen2.5-coder-3b"
  "models/qwen2.5-coder-7b|qwen2.5-coder-7b"
  "models/qwen3-4b|qwen3-4b"
  "models/qwen3-30b|qwen3-30b"
)

run_model() {
  local model_path="$1"
  local model_env="$2"
  shift 2

  echo "========================================================================"
  echo "Two-stage SDPO | group=qwen | model=${model_env} | dataset=${DATASET}"
  echo "========================================================================"

  if [ "$DELAY" -gt 0 ] 2>/dev/null; then
    sleep "$DELAY"
  fi

  MODEL_PATH="$model_path" \
  MODEL_ENV="$model_env" \
  DATASET="$DATASET" \
  bash "${PIPELINE_DIR}/sdpo_two_stage.sh" "$@"
}

for entry in "${MODELS[@]}"; do
  IFS='|' read -r model_path model_env <<< "$entry"
  run_model "$model_path" "$model_env" "$@"
done
