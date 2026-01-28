#!/bin/bash
# ============================================================================
# Batch Runner: Spider Dev (All 20 models)
# ============================================================================
# Usage: LIMIT=200 bash run_spider_dev.sh
# ============================================================================
set -e

LIMIT=${LIMIT:-200}
export LIMIT
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../../.."  # all -> composition -> single_turn -> sh -> root

export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"
source "$SCRIPT_DIR/../../common_config.sh"

echo "========================================================================"
echo "Batch Runner: Spider Dev (All Models)"
echo "========================================================================"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "========================================================================"

LOG_BASE="logs/single_turn/${LIMIT_PREFIX}spider-dev"
SCRIPT_BASE="sh/single_turn/standard/spider-dev"

# All 20 scripts
SCRIPTS=(
    # GRPO (4)
    "grpo/qwen3-4b.sh"
    "grpo/qwen3b.sh"
    "grpo/qwen7b.sh"
    "grpo/qwen3-30b.sh"
    # DRGRPO (4)
    "drgrpo/qwen3-4b.sh"
    "drgrpo/qwen3b.sh"
    "drgrpo/qwen7b.sh"
    "drgrpo/qwen3-30b.sh"
    # DAPO (4)
    "dapo/qwen3-4b.sh"
    "dapo/qwen3b.sh"
    "dapo/qwen7b.sh"
    "dapo/qwen3-30b.sh"
    # Origin (8)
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

run_batch_8() {
    local start_idx=$1
    local batch_num=$2
    local count=0
    echo "[$(date '+%H:%M:%S')] Running batch $batch_num (up to 8 models, 1 GPU each)..."
    for ((j=0; j<8; j++)); do
        local idx=$((start_idx + j))
        if [ $idx -lt ${#SCRIPTS[@]} ]; then
            run_on_gpu "$j" "${SCRIPT_BASE}/${SCRIPTS[$idx]}" "$(get_log_path ${SCRIPTS[$idx]})"
            ((count++))
        fi
    done
    echo ""
    echo "Monitor: tail -f ${LOG_BASE}/*/*.log"
    wait
    echo "[$(date '+%H:%M:%S')] Batch $batch_num completed ($count models)"
}

batch_num=1
for ((i=0; i<${#SCRIPTS[@]}; i+=8)); do
    run_batch_8 $i $batch_num
    ((batch_num++))
done

echo "========================================================================"
echo "[$(date '+%H:%M:%S')] ALL spider-dev completed!"
echo "========================================================================"
