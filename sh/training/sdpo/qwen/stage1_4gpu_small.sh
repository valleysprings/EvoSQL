#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GROUP=small ENTRY_STAGE=stage1 bash "${SCRIPT_DIR}/two_stage_4gpu_groups.sh" "$@"
