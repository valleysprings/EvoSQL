#!/bin/bash
# ============================================================================
# Batch Runner: Spider Test (All 20 models)
# ============================================================================
# Usage: LIMIT=200 bash run_spider_test.sh
# ============================================================================
set -e

# Set LIMIT before sourcing common_config (like multi-turn style)
LIMIT=${LIMIT:-0}
export LIMIT
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."  # Go to project root (composition -> one-pass -> sh -> root)

# Set PYTHONPATH for src module imports
export PYTHONPATH="$PWD:$PYTHONPATH"

# Source common config (LIMIT already set, won't be overwritten)
source "$SCRIPT_DIR/../common_config.sh"

echo "========================================================================"
echo "Batch Runner: Spider Test"
echo "========================================================================"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "========================================================================"

LOG_BASE="logs/one-pass/${LIMIT_PREFIX}spider-test"
SCRIPT_BASE="sh/one-pass/standard/spider-test"

# All 20 scripts
SCRIPTS=(
    "grpo/qwen3-4b.sh"
    "grpo/qwen3b.sh"
    "grpo/qwen7b.sh"
    "grpo/qwen3-30b.sh"
    "drgrpo/qwen3-4b.sh"
    "drgrpo/qwen3b.sh"
    "drgrpo/qwen7b.sh"
    "drgrpo/qwen3-30b.sh"
    "dapo/qwen3-4b.sh"
    "dapo/qwen3b.sh"
    "dapo/qwen7b.sh"
    "dapo/qwen3-30b.sh"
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
    local script=$1  # e.g., "grpo/qwen3-4b.sh"
    echo "${LOG_BASE}/${script%.sh}.log"  # e.g., "logs/.../spider-test/grpo/qwen3-4b.log"
}

run_quad() {
    local s1=$1 s2=$2 s3=$3 s4=$4
    echo "[$(date '+%H:%M:%S')] Running 4 models in parallel..."
    [ -n "$s1" ] && run_on_gpu "0,1" "${SCRIPT_BASE}/$s1" "$(get_log_path $s1)"
    [ -n "$s2" ] && run_on_gpu "2,3" "${SCRIPT_BASE}/$s2" "$(get_log_path $s2)"
    [ -n "$s3" ] && run_on_gpu "4,5" "${SCRIPT_BASE}/$s3" "$(get_log_path $s3)"
    [ -n "$s4" ] && run_on_gpu "6,7" "${SCRIPT_BASE}/$s4" "$(get_log_path $s4)"
    echo ""
    echo "Monitor: tail -f ${LOG_BASE}/*/*.log"
    wait
    echo "[$(date '+%H:%M:%S')] Batch completed"
}

for ((i=0; i<${#SCRIPTS[@]}; i+=4)); do
    run_quad "${SCRIPTS[$i]}" "${SCRIPTS[$((i+1))]:-}" "${SCRIPTS[$((i+2))]:-}" "${SCRIPTS[$((i+3))]:-}"
done

echo "========================================================================"
echo "[$(date '+%H:%M:%S')] ALL spider-test completed!"
echo "========================================================================"
