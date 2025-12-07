#!/bin/bash
# Spider DRGRPO: 运行 spider-test 和 spider-dev 各 4 个 drgrpo 模型 on GPU 0-7

set -e

# ============================================================
# Configuration - 在这里统一调整版本和样本量
# ============================================================
# Usage: bash run_spider_drgrpo.sh [v1|v2|v3]
VERSION=${1:-${VERSION:-v3}}
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-500}
export VERSION LIMIT
# Calculate LIMIT_PREFIX
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../.."
SPIDER_TEST_DIR="${BASE_DIR}/standard/spider-test"
SPIDER_DEV_DIR="${BASE_DIR}/standard/spider-dev"
LOG_DIR_TEST="logs/test_time_scaling/${LIMIT_PREFIX}${VERSION}/spider-test/drgrpo"
LOG_DIR_DEV="logs/test_time_scaling/${LIMIT_PREFIX}${VERSION}/spider-dev/drgrpo"

# Create log directories
mkdir -p "$LOG_DIR_TEST" "$LOG_DIR_DEV"

echo "========================================================================"
echo "Spider DRGRPO: Running 8 drgrpo models on GPU 0-7"
echo "========================================================================"
echo "Datasets: Spider-Test (GPU 0-3), Spider-Dev (GPU 4-7)"
echo "Version: ${VERSION}"
echo "Sample Limit: ${LIMIT} (0 = full dataset)"
echo "Delay: ${DELAY}s"
echo "========================================================================"
echo ""

# Ignore SIGHUP for all child processes (survives SSH disconnect)
trap '' HUP

# Function to run script on specific GPU (with optional delay)
run_on_gpu() {
    local gpu=$1
    local script=$2
    local log=$3

    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT bash "$script" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT bash "$script" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

# Run Spider-Test drgrpo models - GPU 0-3
echo "Starting Spider-Test DRGRPO experiments (GPU 0-3)..."
run_on_gpu 0 "${SPIDER_TEST_DIR}/drgrpo/qwen3b_drgrpo_step15.sh" "${LOG_DIR_TEST}/qwen3b_drgrpo_step15.log"
run_on_gpu 1 "${SPIDER_TEST_DIR}/drgrpo/qwen3-4b_drgrpo_step15.sh" "${LOG_DIR_TEST}/qwen3-4b_drgrpo_step15.log"
run_on_gpu 2 "${SPIDER_TEST_DIR}/drgrpo/qwen7b_drgrpo_step15.sh" "${LOG_DIR_TEST}/qwen7b_drgrpo_step15.log"
run_on_gpu 3 "${SPIDER_TEST_DIR}/drgrpo/qwen3-30b_drgrpo_step15.sh" "${LOG_DIR_TEST}/qwen3-30b_drgrpo_step15.log"

# Run Spider-Dev drgrpo models - GPU 4-7
echo "Starting Spider-Dev DRGRPO experiments (GPU 4-7)..."
run_on_gpu 4 "${SPIDER_DEV_DIR}/drgrpo/qwen3b_drgrpo_step15.sh" "${LOG_DIR_DEV}/qwen3b_drgrpo_step15.log"
run_on_gpu 5 "${SPIDER_DEV_DIR}/drgrpo/qwen3-4b_drgrpo_step15.sh" "${LOG_DIR_DEV}/qwen3-4b_drgrpo_step15.log"
run_on_gpu 6 "${SPIDER_DEV_DIR}/drgrpo/qwen7b_drgrpo_step15.sh" "${LOG_DIR_DEV}/qwen7b_drgrpo_step15.log"
run_on_gpu 7 "${SPIDER_DEV_DIR}/drgrpo/qwen3-30b_drgrpo_step15.sh" "${LOG_DIR_DEV}/qwen3-30b_drgrpo_step15.log"

echo ""
echo "========================================================================"
echo "Spider DRGRPO started! 8 experiments running on GPU 0-7"
echo "========================================================================"
echo ""
echo "Monitor logs:"
echo "  Spider-Test: tail -f ${LOG_DIR_TEST}/*.log"
echo "  Spider-Dev:  tail -f ${LOG_DIR_DEV}/*.log"
echo ""

# Wait for all background jobs to complete
echo "Waiting for all experiments to complete..."
wait
echo "========================================================================"
echo "Spider DRGRPO completed!"
echo "========================================================================"
