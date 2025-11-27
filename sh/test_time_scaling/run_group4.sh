#!/bin/bash
# Group 4: qwen7b + qwen3-30b (8 scripts on GPU 0-7)
# 大模型组 - Bird dataset

set -e

# ============================================================
# Configuration - 在这里统一调整版本和样本量
# ============================================================
# VERSION: rsa / v2 / skeleton / v3 (default: v3)
#
#   rsa      - Random Sample Aggregation (baseline, fast)
#   v2       - Execution-based Selection
#   skeleton - Skeleton-based Mutation (random target)
#   v3       - Skeleton-Constrained with Verifier (RECOMMENDED)
#
# 用法示例:
#   VERSION=v3 LIMIT=100 bash run_group4.sh
#   VERSION=rsa LIMIT=0 bash run_group4.sh  # full dataset with baseline
# ============================================================
VERSION=${VERSION:-rsa}
DELAY=${DELAY:-0}  # 默认等待1小时，可通过环境变量覆盖
LIMIT=${LIMIT:-100}   # 默认100，全量设置为0
export VERSION LIMIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIRD_DIR="${SCRIPT_DIR}/standard/bird"
LOG_DIR="logs/test_time_scaling/${VERSION}"

# Create log directory
mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Group 4: Running qwen7b + qwen3-30b on GPU 0-7"
echo "========================================================================"
echo "Dataset: Bird"
echo "Version: ${VERSION}"
echo "Sample Limit: ${LIMIT} (0 = full dataset)"
echo "Delay: ${DELAY}s"
echo "========================================================================"
echo ""

# Function to run script on specific GPU (with delay)
run_on_gpu() {
    local gpu=$1
    local script=$2
    local log=$3

    CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT nohup bash -c "sleep $DELAY && bash '$script'" > "$log" 2>&1 &
    echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
}

# qwen7b (4 scripts) - GPU 0-3
echo "Starting qwen7b experiments..."
run_on_gpu 0 "${BIRD_DIR}/origin/qwen7b.sh" "${LOG_DIR}/run_bird_qwen7b_origin.log"
run_on_gpu 1 "${BIRD_DIR}/dapo/qwen7b_dapo_step15.sh" "${LOG_DIR}/run_bird_qwen7b_dapo.log"
run_on_gpu 2 "${BIRD_DIR}/grpo/qwen7b_grpo_step15.sh" "${LOG_DIR}/run_bird_qwen7b_grpo.log"
run_on_gpu 3 "${BIRD_DIR}/drgrpo/qwen7b_drgrpo_step15.sh" "${LOG_DIR}/run_bird_qwen7b_drgrpo.log"

# qwen3-30b (4 scripts) - GPU 4-7
echo ""
echo "Starting qwen3-30b experiments..."
run_on_gpu 4 "${BIRD_DIR}/origin/qwen3-30b.sh" "${LOG_DIR}/run_bird_qwen3-30b_origin.log"
run_on_gpu 5 "${BIRD_DIR}/dapo/qwen3-30b_dapo_step15.sh" "${LOG_DIR}/run_bird_qwen3-30b_dapo.log"
run_on_gpu 6 "${BIRD_DIR}/grpo/qwen3-30b_grpo_step15.sh" "${LOG_DIR}/run_bird_qwen3-30b_grpo.log"
run_on_gpu 7 "${BIRD_DIR}/drgrpo/qwen3-30b_drgrpo_step15.sh" "${LOG_DIR}/run_bird_qwen3-30b_drgrpo.log"

echo ""
echo "========================================================================"
echo "Group 4 started! 8 experiments running on GPU 0-7"
echo "========================================================================"
echo ""
echo "Monitor logs:"
echo "  tail -f ${LOG_DIR}/run_bird_qwen7b_*.log"
echo "  tail -f ${LOG_DIR}/run_bird_qwen3-30b_*.log"
echo ""
echo "Check GPU usage:"
echo "  nvidia-smi"
echo ""
echo "Check running processes:"
echo "  ps aux | grep qwen"
echo "========================================================================"
