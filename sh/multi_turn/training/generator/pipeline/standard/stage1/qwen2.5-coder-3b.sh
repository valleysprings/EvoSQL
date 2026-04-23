#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL_PATH=${MODEL_PATH:-models/qwen2.5-coder-3b}
MODEL_ENV=${MODEL_ENV:-qwen2.5-coder-3b}
DATASET=${DATASET:-synsql}

MODEL_PATH="$MODEL_PATH" \
MODEL_ENV="$MODEL_ENV" \
DATASET="$DATASET" \
bash "${PIPELINE_DIR}/sdpo_exec_stage.sh" "$@"
