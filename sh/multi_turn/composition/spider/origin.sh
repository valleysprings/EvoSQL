#!/bin/bash
# Spider Origin: 运行 8 个 origin 模型 on GPU 0-7 (for each dataset)
# Usage: bash run.sh [iteration|lineage|adaptive]

set -e

VERSION=${1:-${VERSION:-iteration}}
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-0}
RESUME=${RESUME:-0}
DEBUG=${DEBUG:-1}
export VERSION LIMIT RESUME DEBUG
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../.."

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
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG bash "$script" "$@" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG bash "$script" "$@" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

# Define model configurations: "model_path|model_tag"
MODELS=(
    "models/qwen2.5-coder-3b|qwen2.5-3b"
    "models/qwen2.5-coder-7b|qwen2.5-7b"
    "models/qwen3-4b-thinking|qwen3-4b"
    "models/qwen3-30b-thinking|qwen3-30b"
    "models/sql-r1-3b|sql-r1-3b"
    "models/sql-r1-7b|sql-r1-7b"
    "models/omnisql-7b|omnisql7b"
    "models/gpt-oss-20b|gptoss20b"
)

# Run for each dataset
for DATASET in spider-dev spider-test; do
    SPIDER_DIR="${BASE_DIR}/standard/${DATASET}"
    LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/${DATASET}/origin"
    mkdir -p "$LOG_DIR"

    echo ""
    echo "Starting ${DATASET} origin experiments (8 models on GPU 0-7)..."

    # Run each model on a separate GPU
    for i in "${!MODELS[@]}"; do
        IFS='|' read -r model_path model_tag <<< "${MODELS[$i]}"
        run_on_gpu $i "${SPIDER_DIR}/origin.sh" "${LOG_DIR}/${model_tag}.log" "$model_path" "$model_tag"
    done

    echo ""
    echo "Monitor: tail -f ${LOG_DIR}/*.log"
    echo "Waiting for ${DATASET} experiments to complete..."
    wait
    echo "${DATASET} Origin completed!"
done

echo ""
echo "All Spider Origin experiments completed!"
