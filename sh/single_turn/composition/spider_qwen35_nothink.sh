#!/bin/bash
# ============================================================================
# Single-Turn: Spider Origin Qwen3.5 (thinking off): 2b + 122a10, Tp=2, GPU 4-7
# ============================================================================
# Usage: LIMIT=200 bash spider_qwen35_nothink.sh
# ============================================================================
set -e

LIMIT=${LIMIT:-0}
K=${K:-16}
CHUNK_SIZE=${CHUNK_SIZE:-200}
export LIMIT K TP_SIZE=2 CHUNK_SIZE
export LOG_SUFFIX=qwen35_nothink
export ENABLE_THINKING=false
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../../.."

export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"
source sh/single_turn/common_config.sh

echo "========================================================================"
echo "Single-Turn: Spider Origin Qwen3.5 (thinking off): 2b + 122a10, Tp=2"
echo "========================================================================"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "========================================================================"

trap '' HUP

MODELS=("qwen3.5-27b" "qwen3.5-122a10")

run_on_gpu() {
    local gpus=$1; local model=$2; local dataset=$3; local log=$4
    CUDA_VISIBLE_DEVICES=$gpus TP_SIZE=2 CHUNK_SIZE=$CHUNK_SIZE LIMIT=$LIMIT bash -c "
        source sh/single_turn/common_config.sh
        run_single_turn $model $dataset origin
    " > "$log" 2>&1 &
    echo "  GPU $gpus: $model on $dataset (PID: $!)"
}

for DATASET in spider-dev spider-test; do

    echo ""
    echo "Starting ${DATASET} origin experiments (Qwen3.5, thinking off)..."

    for i in "${!MODELS[@]}"; do
        model="${MODELS[$i]}"
        LOG_DIR="logs/single_turn/${LIMIT_PREFIX}${DATASET}/${model}"
        mkdir -p "$LOG_DIR"
        run_on_gpu "${GPU_PAIRS[$i]}" "$model" "$DATASET" "${LOG_DIR}/shell.log"
    done

    echo ""
    echo "Monitor: tail -f logs/single_turn/${LIMIT_PREFIX}${DATASET}/*/shell.log"
    echo "Waiting for ${DATASET} experiments to complete..."
    wait
    echo "${DATASET} Origin Qwen3.5 (thinking off) completed!"
done

echo ""
echo "All Spider Origin Qwen3.5 (thinking off) experiments completed!"
