#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

THROUGHPUT_PROFILE="${THROUGHPUT_PROFILE:-aggressive}" \
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}" \
ROLLOUT_RESPONSE_LENGTH="${ROLLOUT_RESPONSE_LENGTH:-1024}" \
GROUP=small ENTRY_STAGE=stage2 STAGE2_INIT_MODE=base \
bash "${SCRIPT_DIR}/two_stage_4gpu_groups.sh" "$@"
