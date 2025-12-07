#!/bin/bash
# Group 6: qwen7b + qwen3-30b (8 scripts on GPU 0-7)
# 大模型组 - Spider-test dataset

set -e

# ============================================================
# Configuration - 在这里统一调整版本和样本量
# ============================================================
# VERSION: v1 / v2 / v3 (default: v3)
#
#   v1       - Random Sample Aggregation (baseline)
#   v2       - Execution-based Selection
#   v3       - Skeleton-based with LLM Verifier (RECOMMENDED)
#
# 用法示例:
#   VERSION=v3 LIMIT=100 bash run_group6.sh
#   VERSION=v1 LIMIT=0 bash run_group6.sh  # full dataset with baseline
# ============================================================
VERSION=${VERSION:-v3}
DELAY=${DELAY:-0}  # 默认等待1小时，可通过环境变量覆盖
LIMIT=${LIMIT:-50}   # 默认50，全量设置为0
export VERSION LIMIT
# Calculate LIMIT_PREFIX
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../.."
SPIDER_DIR="${BASE_DIR}/standard/spider-test"
LOG_DIR="${LIMIT_PREFIX}logs/test_time_scaling/${VERSION}"

# Create log directory
mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Group 6: Running qwen7b + qwen3-30b on GPU 0-7"
echo "========================================================================"
echo "Dataset: Spider-test"
echo "Version: ${VERSION}"
echo "Sample Limit: ${LIMIT} (0 = full dataset)"
echo "Delay: ${DELAY}s"
echo "========================================================================"
echo ""

# Ignore SIGHUP for all child processes (survives SSH disconnect)
trap '' HUP

# Function to run script on specific GPU (with delay)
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

# qwen7b (4 scripts) - GPU 0-3
echo "Starting qwen7b experiments..."
run_on_gpu 0 "${SPIDER_DIR}/origin/qwen7b.sh" "${LOG_DIR}/run_spider-test_qwen7b_origin.log"
run_on_gpu 1 "${SPIDER_DIR}/dapo/qwen7b_dapo_step15.sh" "${LOG_DIR}/run_spider-test_qwen7b_dapo.log"
run_on_gpu 2 "${SPIDER_DIR}/grpo/qwen7b_grpo_step15.sh" "${LOG_DIR}/run_spider-test_qwen7b_grpo.log"
run_on_gpu 3 "${SPIDER_DIR}/drgrpo/qwen7b_drgrpo_step15.sh" "${LOG_DIR}/run_spider-test_qwen7b_drgrpo.log"

# qwen3-30b (4 scripts) - GPU 4-7
echo ""
echo "Starting qwen3-30b experiments..."
run_on_gpu 4 "${SPIDER_DIR}/origin/qwen3-30b.sh" "${LOG_DIR}/run_spider-test_qwen3-30b_origin.log"
run_on_gpu 5 "${SPIDER_DIR}/dapo/qwen3-30b_dapo_step15.sh" "${LOG_DIR}/run_spider-test_qwen3-30b_dapo.log"
run_on_gpu 6 "${SPIDER_DIR}/grpo/qwen3-30b_grpo_step15.sh" "${LOG_DIR}/run_spider-test_qwen3-30b_grpo.log"
run_on_gpu 7 "${SPIDER_DIR}/drgrpo/qwen3-30b_drgrpo_step15.sh" "${LOG_DIR}/run_spider-test_qwen3-30b_drgrpo.log"

echo ""
echo "========================================================================"
echo "Group 6 started! 8 experiments running on GPU 0-7"
echo "========================================================================"
echo ""
echo "Monitor logs:"
echo "  tail -f ${LOG_DIR}/run_spider-test_qwen7b_*.log"
echo "  tail -f ${LOG_DIR}/run_spider-test_qwen3-30b_*.log"
echo ""

# Wait for all background jobs to complete
echo "Waiting for all experiments to complete..."
wait
echo "========================================================================"
echo "Group 6 completed!"
echo "========================================================================"
