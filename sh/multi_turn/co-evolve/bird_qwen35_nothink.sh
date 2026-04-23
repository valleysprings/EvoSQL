#!/bin/bash
# Bird Origin Qwen3.5: 2b + 122a10 (thinking off), Tp=2, chunk=200, GPU 4-7
# Usage: bash bird_qwen35_nothink.sh [self-evolve|co-evolve|adaptive]

set -e

VERSION=${1:-${VERSION:-co-evolve}}
LIMIT=${LIMIT:-100}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

LOG_VERSION="${RUN_LABEL}"
export TP_SIZE=2
export LOG_SUFFIX=qwen35_nothink
export ENABLE_THINKING=false
BIRD_SCRIPT="${SCRIPT_DIR}/../standard/bird.sh"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/bird/"

echo "========================================================================"
echo "Bird Origin Qwen3.5 (thinking off): 2b + 122a10, Tp=2, chunk=${CHUNK_SIZE}"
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
echo "Starting Bird origin experiments (Qwen3.5, thinking off)..."

MODELS=(
    "models/qwen3.5-27b|qwen3.5-27b"
    "models/qwen3.5-122a10|qwen3.5-122a10"
)

GPU_PAIRS=("4,5" "6,7")

for i in "${!MODELS[@]}"; do
    IFS='|' read -r model_path model_tag <<< "${MODELS[$i]}"
    run_on_gpu "${GPU_PAIRS[$i]}" "${BIRD_SCRIPT}" "${LOG_DIR}/${model_tag}.log" "$model_path" "$model_tag"
done

echo ""
echo "Monitor: tail -f ${LOG_DIR}/*.log"
echo "Waiting for all experiments to complete..."
wait
echo "Bird Origin Qwen3.5 (thinking off) completed!"
