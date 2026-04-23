#!/bin/bash
# Spider Origin Qwen3.5: 2b + 122a10 (thinking off), Tp=2, chunk=200, GPU 4-7
# Usage: bash spider_qwen35_nothink.sh [self-evolve|co-evolve|adaptive]

set -e

VERSION=${1:-${VERSION:-self-evolve}}
LIMIT=${LIMIT:-0}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

LOG_VERSION="${RUN_LABEL}"
export TP_SIZE=2
export LOG_SUFFIX=qwen35_nothink
export ENABLE_THINKING=false
echo "========================================================================"
echo "Spider Origin Qwen3.5 (thinking off): 2b + 122a10, Tp=2, chunk=${CHUNK_SIZE}"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG}"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpus=$1; local script=$2; local log=$3
    shift 3
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpus TP_SIZE=2 CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE ENABLE_THINKING=$ENABLE_THINKING bash "$script" "$@" ) > "$log" 2>&1 &
        echo "  GPU $gpus: $1 (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpus TP_SIZE=2 CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE ENABLE_THINKING=$ENABLE_THINKING bash "$script" "$@" > "$log" 2>&1 &
        echo "  GPU $gpus: $1 (PID: $!)"
    fi
}

MODELS=(
    "models/qwen3.5-27b|qwen3.5-27b"
    "models/qwen3.5-122a10|qwen3.5-122a10"
)

GPU_PAIRS=("4,5" "6,7")

for DATASET in spider-dev spider-test; do
    SPIDER_SCRIPT="${SCRIPT_DIR}/../standard/${DATASET}.sh"

    echo ""
    echo "Starting ${DATASET} origin experiments (Qwen3.5, thinking off)..."

    for i in "${!MODELS[@]}"; do
        IFS='|' read -r model_path model_tag <<< "${MODELS[$i]}"
        LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${DATASET}/${model_tag}"
        mkdir -p "$LOG_DIR"
        run_on_gpu "${GPU_PAIRS[$i]}" "${SPIDER_SCRIPT}" "${LOG_DIR}/shell.log" "$model_path" "$model_tag"
    done

    echo ""
    echo "Monitor: tail -f logs/multi_turn/${LIMIT_PREFIX}${RUN_LABEL}/${DATASET}/*/shell.log"
    echo "Waiting for ${DATASET} experiments to complete..."
    wait
    echo "${DATASET} Origin Qwen3.5 (thinking off) completed!"
done

echo ""
echo "All Spider Origin Qwen3.5 (thinking off) experiments completed!"
