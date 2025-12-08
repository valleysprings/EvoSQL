#!/bin/bash
# Spider-test Large Models: qwen7b + qwen3-30b (8 scripts on GPU 0-7)
# Usage: VERSION=v3 LIMIT=100 bash run_large.sh

set -e

VERSION=${VERSION:-v3}
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-100}
export VERSION LIMIT
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../../.."
SPIDER_DIR="${BASE_DIR}/standard/spider-test"
LOG_DIR="logs/multi-turn/${LIMIT_PREFIX}${VERSION}/spider-test"

mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Spider-test Large Models: qwen7b + qwen3-30b on GPU 0-7"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Delay: ${DELAY}s"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpu=$1; local script=$2; local log=$3
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT bash "$script" ) > "$log" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT bash "$script" > "$log" 2>&1 &
    fi
    echo "  GPU $gpu: $(basename $script) (PID: $!)"
}

echo "Starting qwen7b experiments (GPU 0-3)..."
run_on_gpu 0 "${SPIDER_DIR}/origin/qwen7b.sh" "${LOG_DIR}/qwen7b_origin.log"
run_on_gpu 1 "${SPIDER_DIR}/dapo/qwen7b.sh" "${LOG_DIR}/qwen7b_dapo.log"
run_on_gpu 2 "${SPIDER_DIR}/grpo/qwen7b.sh" "${LOG_DIR}/qwen7b_grpo.log"
run_on_gpu 3 "${SPIDER_DIR}/drgrpo/qwen7b.sh" "${LOG_DIR}/qwen7b_drgrpo.log"

echo ""
echo "Starting qwen3-30b experiments (GPU 4-7)..."
run_on_gpu 4 "${SPIDER_DIR}/origin/qwen3-30b.sh" "${LOG_DIR}/qwen3-30b_origin.log"
run_on_gpu 5 "${SPIDER_DIR}/dapo/qwen3-30b.sh" "${LOG_DIR}/qwen3-30b_dapo.log"
run_on_gpu 6 "${SPIDER_DIR}/grpo/qwen3-30b.sh" "${LOG_DIR}/qwen3-30b_grpo.log"
run_on_gpu 7 "${SPIDER_DIR}/drgrpo/qwen3-30b.sh" "${LOG_DIR}/qwen3-30b_drgrpo.log"

echo ""
echo "Monitor: tail -f ${LOG_DIR}/*.log"
echo "Waiting for all experiments to complete..."
wait
echo "Spider-test Large Models completed!"
