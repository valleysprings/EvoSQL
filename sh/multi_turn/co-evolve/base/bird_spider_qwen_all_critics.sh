#!/bin/bash
# Run bird_spider_qwen.sh across all co-evolve critic variants.
#
# Usage:
#   bash sh/multi_turn/co-evolve/base/bird_spider_qwen_all_critics.sh
#   LIMIT=200 DATASET=bird GPU_GROUPS='0;1;2;3' bash sh/multi_turn/co-evolve/base/bird_spider_qwen_all_critics.sh
#   CRITIC_VARIANTS='group-cluster-no-score pairwise-reward' bash sh/multi_turn/co-evolve/base/bird_spider_qwen_all_critics.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SCRIPT="${SCRIPT_DIR}/bird_spider_qwen.sh"

if [ ! -f "$BASE_SCRIPT" ]; then
    echo "Missing base script: $BASE_SCRIPT" >&2
    exit 1
fi

# Format: CRITIC_MODE or CRITIC_MODE:CRITIC_PROMPT.
# Keep this list aligned with sh/multi_turn/common_config.sh.
DEFAULT_CRITIC_VARIANTS=(
    # "no-group:1_score"
    # "no-group:4_score"
    "group:1_score"
    # "group:4_score"
    # "group-cluster-no-score"
    # "group-cluster-score:1_score"
    # "group-cluster-score:4_score"
    # "pairwise-reward"
)

if [ -n "${CRITIC_VARIANTS:-}" ]; then
    # shellcheck disable=SC2206
    VARIANTS=(${CRITIC_VARIANTS})
else
    VARIANTS=("${DEFAULT_CRITIC_VARIANTS[@]}")
fi

export VERSION="${VERSION:-co-evolve}"
export RESUME_FROM_ELICIT="${RESUME_FROM_ELICIT:-${RESUME:-0}}"
export TTS2_AUTO_RLAUNCH="${TTS2_AUTO_RLAUNCH:-0}"
export LOCAL_DEBUG="${LOCAL_DEBUG:-0}"
export CO_EVOLVE_CRITIC_IN_RUN_LABEL=1

echo "========================================================================"
echo "Running co-evolve critic variants with ${BASE_SCRIPT}"
echo "Variants: ${VARIANTS[*]}"
echo "VERSION=${VERSION} LIMIT=${LIMIT:-100} DATASET=${DATASET:-bird} GPU_GROUPS=${GPU_GROUPS:-0;1;2;3}"
echo "ResumeFromElicit=${RESUME_FROM_ELICIT:-0}"
echo "========================================================================"

for variant in "${VARIANTS[@]}"; do
    mode="${variant%%:*}"
    prompt="${variant#*:}"
    if [ "$mode" = "$prompt" ]; then
        prompt="1_score"
        log_suffix="$mode"
    else
        log_suffix="${mode}-${prompt}"
    fi

    echo ""
    echo "========================================================================"
    echo "Starting critic variant: CRITIC_MODE=${mode}, CRITIC_PROMPT=${prompt}, RUN_LABEL=co-evolve_${log_suffix}"
    echo "========================================================================"

    CRITIC_MODE="$mode" \
    CRITIC_PROMPT="$prompt" \
    LOG_SUFFIX="" \
    bash "$BASE_SCRIPT" "$VERSION"

    echo "Completed critic variant: CRITIC_MODE=${mode}, CRITIC_PROMPT=${prompt}, RUN_LABEL=co-evolve_${log_suffix}"
done

echo ""
echo "All critic variants completed."
