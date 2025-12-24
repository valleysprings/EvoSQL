#!/bin/bash
# Bird DAPO: 运行 4 个 dapo 模型 on GPU 0-3
# Usage: bash run_0-3.sh [v1|v2|v3]

set -e

VERSION=${1:-${VERSION:-v3}}
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-200}
RESUME=${RESUME:-0}
export VERSION LIMIT RESUME
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../../.."
BIRD_DIR="${BASE_DIR}/standard/bird"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/bird/dapo"

mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Bird DAPO: Running 4 dapo models on GPU 0-3"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Delay: ${DELAY}s"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpu=$1; local script=$2; local log=$3
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME bash "$script" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME bash "$script" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

echo "Starting Bird dapo experiments..."
run_on_gpu 0 "${BIRD_DIR}/dapo/qwen3b.sh" "${LOG_DIR}/qwen3b.log"
run_on_gpu 1 "${BIRD_DIR}/dapo/qwen3-4b.sh" "${LOG_DIR}/qwen3-4b.log"
run_on_gpu 2 "${BIRD_DIR}/dapo/qwen7b.sh" "${LOG_DIR}/qwen7b.log"
run_on_gpu 3 "${BIRD_DIR}/dapo/qwen3-30b.sh" "${LOG_DIR}/qwen3-30b.log"

echo ""
echo "Monitor: tail -f ${LOG_DIR}/*.log"
echo "Waiting for all experiments to complete..."
wait
echo "Bird DAPO completed!"
