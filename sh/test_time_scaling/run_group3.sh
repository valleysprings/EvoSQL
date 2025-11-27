#!/bin/bash
# Group 3: qwen3b + qwen3-4b (8 scripts on GPU 0-7)
# 小模型组 - Bird dataset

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
#   VERSION=v3 LIMIT=100 bash run_group3.sh
#   VERSION=rsa LIMIT=0 bash run_group3.sh  # full dataset with baseline
# ============================================================
VERSION=${VERSION:-rsa}
DELAY=${DELAY:-0}    # 默认不等待，可通过环境变量设置延迟秒数
LIMIT=${LIMIT:-100}  # 默认100，全量设置为0
export VERSION LIMIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIRD_DIR="${SCRIPT_DIR}/standard/bird"
LOG_DIR="logs/test_time_scaling/${VERSION}"

# Create log directory
mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Group 3: Running qwen3b + qwen3-4b on GPU 0-7"
echo "========================================================================"
echo "Dataset: Bird"
echo "Version: ${VERSION}"
echo "Sample Limit: ${LIMIT} (0 = full dataset)"
echo "Delay: ${DELAY}s"
echo "========================================================================"
echo ""

# Function to run script on specific GPU (with optional delay)
run_on_gpu() {
    local gpu=$1
    local script=$2
    local log=$3

    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT nohup bash -c "sleep $DELAY && bash '$script'" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT nohup bash "$script" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

# qwen3b (4 scripts) - GPU 0-3
echo "Starting qwen3b experiments..."
run_on_gpu 0 "${BIRD_DIR}/origin/qwen3b.sh" "${LOG_DIR}/run_bird_qwen3b_origin.log"
run_on_gpu 1 "${BIRD_DIR}/dapo/qwen3b_dapo_step15.sh" "${LOG_DIR}/run_bird_qwen3b_dapo.log"
run_on_gpu 2 "${BIRD_DIR}/grpo/qwen3b_grpo_step15.sh" "${LOG_DIR}/run_bird_qwen3b_grpo.log"
run_on_gpu 3 "${BIRD_DIR}/drgrpo/qwen3b_drgrpo_step15.sh" "${LOG_DIR}/run_bird_qwen3b_drgrpo.log"

# qwen3-4b (4 scripts) - GPU 4-7
echo ""
echo "Starting qwen3-4b experiments..."
run_on_gpu 4 "${BIRD_DIR}/origin/qwen3-4b.sh" "${LOG_DIR}/run_bird_qwen3-4b_origin.log"
run_on_gpu 5 "${BIRD_DIR}/dapo/qwen3-4b_dapo_step15.sh" "${LOG_DIR}/run_bird_qwen3-4b_dapo.log"
run_on_gpu 6 "${BIRD_DIR}/grpo/qwen3-4b_grpo_step15.sh" "${LOG_DIR}/run_bird_qwen3-4b_grpo.log"
run_on_gpu 7 "${BIRD_DIR}/drgrpo/qwen3-4b_drgrpo_step15.sh" "${LOG_DIR}/run_bird_qwen3-4b_drgrpo.log"

echo ""
echo "========================================================================"
echo "Group 3 started! 8 experiments running on GPU 0-7"
echo "========================================================================"
echo ""
echo "Monitor logs:"
echo "  tail -f ${LOG_DIR}/run_bird_qwen3b_*.log"
echo "  tail -f ${LOG_DIR}/run_bird_qwen3-4b_*.log"
echo ""
echo "Check GPU usage:"
echo "  nvidia-smi"
echo ""
echo "Check running processes:"
echo "  ps aux | grep qwen"
echo "========================================================================"
