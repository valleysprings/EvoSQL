#!/bin/bash
# Spider DRGRPO with Force Mutation + Over-Generation
# 强制mutation + over-generation (x4)
# 运行 spider-test 和 spider-dev 各 4 个 drgrpo 模型 on GPU 0-7

set -e

# ============================================================
# Configuration - 使用 v3-force-overgen 版本
# ============================================================
VERSION=v3-force-overgen
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-0}
RESUME=${RESUME:-0}
export VERSION LIMIT RESUME
# Calculate LIMIT_PREFIX
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../../.."
SPIDER_TEST_DIR="${BASE_DIR}/standard/spider-test"
SPIDER_DEV_DIR="${BASE_DIR}/standard/spider-dev"
LOG_DIR_TEST="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/spider-test/drgrpo"
LOG_DIR_DEV="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/spider-dev/drgrpo"

# Create log directories
mkdir -p "$LOG_DIR_TEST" "$LOG_DIR_DEV"

echo "========================================================================"
echo "Spider DRGRPO (Force + Over-Gen): Running 8 drgrpo models on GPU 0-7"
echo "========================================================================"
echo "Datasets: Spider-Test (GPU 0-3), Spider-Dev (GPU 4-7)"
echo "Version: ${VERSION}"
echo "  --no-skip-consistent: 不跳过一致问题"
echo "  --force-mutation: 即使LLM选NONE也强制mutation"
echo "  --rollout-multiplier 4: over-generation x4"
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
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME bash "$script" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME bash "$script" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

# Run Spider-Test drgrpo models - GPU 0-3
echo "Starting Spider-Test drgrpo experiments with force + overgen (GPU 0-3)..."
run_on_gpu 0 "${SPIDER_TEST_DIR}/drgrpo/qwen3b.sh" "${LOG_DIR_TEST}/qwen3b.log"
run_on_gpu 1 "${SPIDER_TEST_DIR}/drgrpo/qwen3-4b.sh" "${LOG_DIR_TEST}/qwen3-4b.log"
run_on_gpu 2 "${SPIDER_TEST_DIR}/drgrpo/qwen7b.sh" "${LOG_DIR_TEST}/qwen7b.log"
run_on_gpu 3 "${SPIDER_TEST_DIR}/drgrpo/qwen3-30b.sh" "${LOG_DIR_TEST}/qwen3-30b.log"

# Run Spider-Dev drgrpo models - GPU 4-7
echo "Starting Spider-Dev drgrpo experiments with force + overgen (GPU 4-7)..."
run_on_gpu 4 "${SPIDER_DEV_DIR}/drgrpo/qwen3b.sh" "${LOG_DIR_DEV}/qwen3b.log"
run_on_gpu 5 "${SPIDER_DEV_DIR}/drgrpo/qwen3-4b.sh" "${LOG_DIR_DEV}/qwen3-4b.log"
run_on_gpu 6 "${SPIDER_DEV_DIR}/drgrpo/qwen7b.sh" "${LOG_DIR_DEV}/qwen7b.log"
run_on_gpu 7 "${SPIDER_DEV_DIR}/drgrpo/qwen3-30b.sh" "${LOG_DIR_DEV}/qwen3-30b.log"

echo ""
echo "========================================================================"
echo "Spider DRGRPO (Force + Over-Gen) started! 8 experiments running on GPU 0-7"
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
echo "Spider DRGRPO (Force + Over-Gen) completed!"
echo "========================================================================"
