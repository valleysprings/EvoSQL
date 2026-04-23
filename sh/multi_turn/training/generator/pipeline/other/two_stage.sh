#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATASET=${DATASET:-synsql}
DELAY=${DELAY:-0}

MODELS=(
  "models/sql-r1-3b|sql-r1-3b"
  "models/sql-r1-7b|sql-r1-7b"
  "models/omnisql-7b|omnisql-7b"
  "models/gpt-oss-20b|gpt-oss-20b"
)

run_model() {
  local model_path="$1"
  local model_env="$2"
  shift 2

  echo "========================================================================"
  echo "Two-stage SDPO | group=other | model=${model_env} | dataset=${DATASET}"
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
