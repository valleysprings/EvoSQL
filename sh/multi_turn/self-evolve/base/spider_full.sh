#!/bin/bash
# Spider Origin: 运行 8 个 origin 模型 on GPU 0-7 (for each dataset)
# Usage: bash spider_full.sh [self-evolve|co-evolve|adaptive]

set -e

# Set composition-specific defaults before sourcing common config
VERSION=${1:-${VERSION:-self-evolve}}
LIMIT=${LIMIT:-200}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}

# Source common config for model definitions
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../common_config.sh"

LOG_VERSION="${RUN_LABEL}"

echo "========================================================================"
echo "Spider Origin: Running 8 origin models on GPU 0-7"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG} | Delay: ${DELAY}s"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpu=$1; local script=$2; local log=$3
    shift 3  # Remove first 3 arguments, remaining are script arguments
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE bash "$script" "$@" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE bash "$script" "$@" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

# for DATASET in spider-dev spider-test; do
for DATASET in spider-dev; do
    SPIDER_SCRIPT="${SCRIPT_DIR}/../../standard/${DATASET}.sh"

    echo ""
    echo "Starting ${DATASET} origin experiments (8 models on GPU 0-7)..."

    # Run each model on a separate GPU
    for i in "${!ORIGIN_MODELS[@]}"; do
        IFS='|' read -r model_path model_tag <<< "${ORIGIN_MODELS[$i]}"
        LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${DATASET}/${model_tag}"
        mkdir -p "$LOG_DIR"
        run_on_gpu $i "${SPIDER_SCRIPT}" "${LOG_DIR}/shell.log" "$model_path" "$model_tag"
    done

    echo ""
    echo "Monitor: tail -f logs/multi_turn/${LIMIT_PREFIX}${RUN_LABEL}/${DATASET}/*/shell.log"
    echo "Waiting for ${DATASET} experiments to complete..."
    wait
    echo "${DATASET} Origin completed!"
done

echo ""
echo "All Spider Origin experiments completed!"
