#!/bin/bash
# Spider Origin Machine 1: 前 4 个 origin 模型, Tp=2, chunk=200
# Usage: bash spider_qwen.sh [self-evolve|co-evolve|adaptive]

set -e

VERSION=${1:-${VERSION:-self-evolve}}
LIMIT=${LIMIT:-0}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

LOG_VERSION="${RUN_LABEL}"
export TP_SIZE=2
export LOG_SUFFIX=machine1
echo "========================================================================"
echo "Spider Origin Machine 1: 4 models, Tp=2, chunk=${CHUNK_SIZE}"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG}"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpus=$1; local script=$2; local log=$3
    shift 3
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpus TP_SIZE=2 CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE bash "$script" "$@" ) > "$log" 2>&1 &
        echo "  GPU $gpus: $(basename $script) $1 (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpus TP_SIZE=2 CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE bash "$script" "$@" > "$log" 2>&1 &
        echo "  GPU $gpus: $1 (PID: $!)"
    fi
}

MODELS=(
    "models/qwen2.5-coder-7b|qwen2.5-7b"
    "models/qwen3-4b|qwen3-4b"
    "models/qwen3-30b|qwen3-30b"
)

GPU_PAIRS=("0,1" "2,3" "4,5" "6,7")

for DATASET in spider-dev spider-test; do
    SPIDER_SCRIPT="${SCRIPT_DIR}/../standard/${DATASET}.sh"

    echo ""
    echo "Starting ${DATASET} origin experiments (4 models, Tp=2)..."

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
    echo "${DATASET} Origin Machine 1 completed!"
done

echo ""
echo "All Spider Origin Machine 1 experiments completed!"
