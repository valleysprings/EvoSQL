#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================================================"
echo "Two-stage SDPO aggregation run: all 8 models"
echo "========================================================================"

bash "${SCRIPT_DIR}/qwen/two_stage.sh" "$@"
bash "${SCRIPT_DIR}/other/two_stage.sh" "$@"
