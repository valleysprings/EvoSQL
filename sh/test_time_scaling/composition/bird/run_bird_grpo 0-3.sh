#!/bin/bash
# Bird GRPO: 运行 4 个 grpo 模型 (qwen3b, qwen3-4b, qwen7b, qwen3-30b) on GPU 0-3

set -e

# ============================================================
# Configuration - 在这里统一调整版本和样本量
# ============================================================
# Usage: bash "run_bird_grpo 0-3.sh" [v1|v2|v3]
VERSION=${1:-${VERSION:-v3}}
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-100}
export VERSION LIMIT
# Calculate LIMIT_PREFIX
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../.."
BIRD_DIR="${BASE_DIR}/standard/bird"
LOG_DIR="logs/test_time_scaling/${LIMIT_PREFIX}${VERSION}/bird/grpo"

# Create log directory
mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Bird GRPO: Running 4 grpo models on GPU 0-3"
echo "========================================================================"
echo "Dataset: Bird"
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

# Run 4 grpo models - GPU 0-3
echo "Starting Bird grpo experiments..."
run_on_gpu 0 "${BIRD_DIR}/grpo/qwen3b_grpo_step15.sh" "${LOG_DIR}/qwen3b.log"
run_on_gpu 1 "${BIRD_DIR}/grpo/qwen3-4b_grpo_step15.sh" "${LOG_DIR}/qwen3-4b.log"
run_on_gpu 2 "${BIRD_DIR}/grpo/qwen7b_grpo_step15.sh" "${LOG_DIR}/qwen7b.log"
run_on_gpu 3 "${BIRD_DIR}/grpo/qwen3-30b_grpo_step15.sh" "${LOG_DIR}/qwen3-30b.log"

echo ""
echo "========================================================================"
echo "Bird GRPO started! 4 experiments running on GPU 0-3"
echo "========================================================================"
echo ""
echo "Monitor logs:"
echo "  tail -f ${LOG_DIR}/*.log"
echo ""

# Wait for all background jobs to complete
echo "Waiting for all experiments to complete..."
wait
echo "========================================================================"
echo "Bird GRPO completed!"
echo "========================================================================"
