#!/bin/bash
# ============================================================================
# Single-Turn: BIRD Origin Machine 2 (4 models, Tp=2, chunk=200, GPU 0-7)
# ============================================================================
# Usage: LIMIT=200 bash bird_machine2.sh
# ============================================================================
set -e

LIMIT=${LIMIT:-0}
K=${K:-16}
CHUNK_SIZE=${CHUNK_SIZE:-200}
export LIMIT K TP_SIZE=2 CHUNK_SIZE
export LOG_SUFFIX=machine2
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../../.."

export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"
source sh/single_turn/common_config.sh

echo "========================================================================"
echo "Single-Turn: BIRD Origin Machine 2 (4 models, Tp=2, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "========================================================================"

trap '' HUP

MODELS=("sql-r1-3b" "sql-r1-7b" "omni7b" "gptoss20b")
GPU_PAIRS=("0,1" "2,3" "4,5" "6,7")

run_on_gpu() {
    local gpus=$1; local model=$2; local log=$3
    CUDA_VISIBLE_DEVICES=$gpus TP_SIZE=2 CHUNK_SIZE=$CHUNK_SIZE LIMIT=$LIMIT bash -c "
        source sh/single_turn/common_config.sh
        run_single_turn $model bird origin
    " > "$log" 2>&1 &
    echo "  GPU $gpus: $model (PID: $!)"
}

echo "Starting BIRD origin experiments (4 models, Tp=2)..."

for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    LOG_DIR="logs/single_turn/${LIMIT_PREFIX}bird/${model}"
    mkdir -p "$LOG_DIR"
    run_on_gpu "${GPU_PAIRS[$i]}" "$model" "${LOG_DIR}/shell.log"
done

echo ""
echo "Monitor: tail -f logs/single_turn/${LIMIT_PREFIX}bird/*/shell.log"
echo "Waiting for all experiments to complete..."
wait
echo "BIRD Origin Machine 2 completed!"
