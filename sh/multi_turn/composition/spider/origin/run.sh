#!/bin/bash
# Spider Origin: 运行 8 个 origin 模型 on GPU 0-7 (for each dataset)
# Usage: bash run.sh [iteration|lineage]

set -e

VERSION=${1:-${VERSION:-lineage}}
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-200}
RESUME=${RESUME:-0}
DEBUG=${DEBUG:-1}
export VERSION LIMIT RESUME DEBUG
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../../.."

echo "========================================================================"
echo "Spider Origin: Running 8 origin models on GPU 0-7"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG} | Delay: ${DELAY}s"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpu=$1; local script=$2; local log=$3
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG bash "$script" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG bash "$script" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

# Run for each dataset
for DATASET in spider-dev spider-test; do
    SPIDER_DIR="${BASE_DIR}/standard/${DATASET}"
    LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/${DATASET}/origin"
    mkdir -p "$LOG_DIR"

    echo ""
    echo "Starting ${DATASET} origin experiments (8 models on GPU 0-7)..."
    run_on_gpu 0 "${SPIDER_DIR}/origin/qwen3b.sh" "${LOG_DIR}/qwen3b.log"
    run_on_gpu 1 "${SPIDER_DIR}/origin/qwen7b.sh" "${LOG_DIR}/qwen7b.log"
    run_on_gpu 2 "${SPIDER_DIR}/origin/qwen3-4b.sh" "${LOG_DIR}/qwen3-4b.log"
    run_on_gpu 3 "${SPIDER_DIR}/origin/qwen3-30b.sh" "${LOG_DIR}/qwen3-30b.log"
    run_on_gpu 4 "${SPIDER_DIR}/origin/sql3b.sh" "${LOG_DIR}/sql3b.log"
    run_on_gpu 5 "${SPIDER_DIR}/origin/sql7b.sh" "${LOG_DIR}/sql7b.log"
    run_on_gpu 6 "${SPIDER_DIR}/origin/omni7b.sh" "${LOG_DIR}/omni7b.log"
    run_on_gpu 7 "${SPIDER_DIR}/origin/gptoss20b.sh" "${LOG_DIR}/gptoss20b.log"

    echo ""
    echo "Monitor: tail -f ${LOG_DIR}/*.log"
    echo "Waiting for ${DATASET} experiments to complete..."
    wait
    echo "${DATASET} Origin completed!"
done

echo ""
echo "All Spider Origin experiments completed!"
