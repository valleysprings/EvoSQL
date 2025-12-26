#!/bin/bash
# ============================================================================
# Batch Runner: Spider Dev (Origin models only - 8 models)
# ============================================================================
# Usage: LIMIT=200 bash run_spider_dev.sh
# ============================================================================
set -e

LIMIT=${LIMIT:-200}
export LIMIT
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../../.."  # origin -> composition -> single_turn -> sh -> root

export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"
source "$SCRIPT_DIR/../../common_config.sh"

echo "========================================================================"
echo "Batch Runner: Spider Dev (Origin Only)"
echo "========================================================================"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "========================================================================"

LOG_BASE="logs/single_turn/${LIMIT_PREFIX}spider-dev"
SCRIPT_BASE="sh/single_turn/standard/spider-dev"

# Origin models only (8 scripts)
SCRIPTS=(
    "origin/qwen3-4b.sh"
    "origin/qwen3b.sh"
    "origin/qwen7b.sh"
    "origin/qwen3-30b.sh"
    "origin/omni7b.sh"
    "origin/sql3b.sh"
    "origin/sql7b.sh"
    "origin/gptoss20b.sh"
)

run_on_gpu() {
    local gpu_ids=$1; local script=$2; local log_path=$3
    mkdir -p "$(dirname "$log_path")"
    GPU_IDS=$gpu_ids LIMIT=$LIMIT bash "$script" > "$log_path" 2>&1 &
    echo "  GPU $gpu_ids: $(basename $script) -> $log_path (PID: $!)"
}

get_log_path() {
    local script=$1
    echo "${LOG_BASE}/${script%.sh}.log"
}

run_all_8() {
    echo "[$(date '+%H:%M:%S')] Running all 8 models in parallel (1 GPU each)..."
    for i in "${!SCRIPTS[@]}"; do
        run_on_gpu "$i" "${SCRIPT_BASE}/${SCRIPTS[$i]}" "$(get_log_path ${SCRIPTS[$i]})"
    done
    echo ""
    echo "Monitor: tail -f ${LOG_BASE}/origin/*.log"
    wait
    echo "[$(date '+%H:%M:%S')] All models completed"
}

run_all_8

echo "========================================================================"
echo "[$(date '+%H:%M:%S')] ALL spider-dev (origin) completed!"
echo "========================================================================"
