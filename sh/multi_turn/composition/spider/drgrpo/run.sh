#!/bin/bash
# Spider DRGRPO: 运行 spider-test 和 spider-dev 各 4 个 drgrpo 模型 on GPU 0-7
# Usage: bash run.sh [iteration|lineage]

set -e

VERSION=${1:-${VERSION:-lineage}}
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-0}
RESUME=${RESUME:-0}
export VERSION LIMIT RESUME
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../../.."
SPIDER_TEST_DIR="${BASE_DIR}/standard/spider-test"
SPIDER_DEV_DIR="${BASE_DIR}/standard/spider-dev"
LOG_DIR_TEST="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/spider-test/drgrpo"
LOG_DIR_DEV="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/spider-dev/drgrpo"

mkdir -p "$LOG_DIR_TEST" "$LOG_DIR_DEV"

echo "========================================================================"
echo "Spider DRGRPO: Running 8 drgrpo models on GPU 0-7"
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

echo "Starting Spider-Test drgrpo experiments (GPU 0-3)..."
run_on_gpu 0 "${SPIDER_TEST_DIR}/drgrpo/qwen3b.sh" "${LOG_DIR_TEST}/qwen3b.log"
run_on_gpu 1 "${SPIDER_TEST_DIR}/drgrpo/qwen3-4b.sh" "${LOG_DIR_TEST}/qwen3-4b.log"
run_on_gpu 2 "${SPIDER_TEST_DIR}/drgrpo/qwen7b.sh" "${LOG_DIR_TEST}/qwen7b.log"
run_on_gpu 3 "${SPIDER_TEST_DIR}/drgrpo/qwen3-30b.sh" "${LOG_DIR_TEST}/qwen3-30b.log"

echo "Starting Spider-Dev drgrpo experiments (GPU 4-7)..."
run_on_gpu 4 "${SPIDER_DEV_DIR}/drgrpo/qwen3b.sh" "${LOG_DIR_DEV}/qwen3b.log"
run_on_gpu 5 "${SPIDER_DEV_DIR}/drgrpo/qwen3-4b.sh" "${LOG_DIR_DEV}/qwen3-4b.log"
run_on_gpu 6 "${SPIDER_DEV_DIR}/drgrpo/qwen7b.sh" "${LOG_DIR_DEV}/qwen7b.log"
run_on_gpu 7 "${SPIDER_DEV_DIR}/drgrpo/qwen3-30b.sh" "${LOG_DIR_DEV}/qwen3-30b.log"

echo ""
echo "Monitor: tail -f ${LOG_DIR_TEST}/*.log ${LOG_DIR_DEV}/*.log"
echo "Waiting for all experiments to complete..."
wait
echo "Spider DRGRPO completed!"
