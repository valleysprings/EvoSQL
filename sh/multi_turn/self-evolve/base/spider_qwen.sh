#!/bin/bash
# Spider Qwen Family: 运行 8 个 qwen family 模型 on GPU 0-7
# Usage: bash spider_qwen.sh [self-evolve|co-evolve|adaptive]

set -e

VERSION=${1:-${VERSION:-self-evolve}}
LIMIT=${LIMIT:-0}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../common_config.sh"

LOG_VERSION="${RUN_LABEL}"
export TP_SIZE=1
echo "========================================================================"
echo "Spider Qwen Family: Running 8 models on GPU 0-7 (Tp=1, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG} | Delay: ${DELAY}s"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpu=$1; local script=$2; local log=$3
    shift 3
    local enable_thinking=$3
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu TP_SIZE=1 CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE ENABLE_THINKING="$enable_thinking" bash "$script" "$1" "$2" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $2 (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu TP_SIZE=1 CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE ENABLE_THINKING="$enable_thinking" bash "$script" "$1" "$2" > "$log" 2>&1 &
        echo "  GPU $gpu: $2 (PID: $!)"
    fi
}

CASES=(
    "qwen3-4b-think|models/qwen3-4b|true"
    "qwen3-4b-nothink|models/qwen3-4b|false"
    "qwen3-8b-think|models/qwen3-8b|true"
    "qwen3-8b-nothink|models/qwen3-8b|false"
    "qwen2.5-coder-3b|models/qwen2.5-coder-3b|"
    "qwen2.5-coder-7b|models/qwen2.5-coder-7b|"
    "sql-r1-7b|models/sql-r1-7b|"
    "omni7b|models/omnisql-7b|"
)

GPU_IDS=("0" "1" "2" "3" "4" "5" "6" "7")

for DATASET in spider-dev spider-test; do
    SPIDER_SCRIPT="${SCRIPT_DIR}/../../standard/${DATASET}.sh"

    echo ""
    echo "Starting ${DATASET} qwen family experiments (8 models, Tp=1)..."

    for i in "${!CASES[@]}"; do
        IFS='|' read -r name model_path enable_thinking <<< "${CASES[$i]}"
        LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${DATASET}/${name}"
        mkdir -p "$LOG_DIR"
        run_on_gpu "${GPU_IDS[$i]}" "${SPIDER_SCRIPT}" "${LOG_DIR}/shell.log" "$model_path" "$name" "$enable_thinking"
    done

    echo ""
    echo "Monitor: tail -f logs/multi_turn/${LIMIT_PREFIX}${RUN_LABEL}/${DATASET}/*/shell.log"
    echo "Waiting for ${DATASET} experiments to complete..."
    wait
    echo "${DATASET} qwen family sweep completed!"
done

echo ""
echo "All Spider qwen family experiments completed!"
