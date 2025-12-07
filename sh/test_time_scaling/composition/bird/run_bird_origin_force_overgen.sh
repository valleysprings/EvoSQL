#!/bin/bash
# Bird Origin with Force Mutation + Over-Generation
# 强制mutation + over-generation (x4)
# 运行 4 个 origin 模型 on GPU 0-3

set -e

# ============================================================
# Configuration - 使用 v3-force-overgen 版本
# ============================================================
VERSION=v3-force-overgen
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-200}
export VERSION LIMIT
# Calculate LIMIT_PREFIX
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../.."
BIRD_DIR="${BASE_DIR}/standard/bird"
LOG_DIR="logs/test_time_scaling/${LIMIT_PREFIX}${VERSION}/bird/origin"

# Create log directory
mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Bird Origin (Force + Over-Gen): Running 4 origin models on GPU 0-3"
echo "========================================================================"
echo "Dataset: Bird"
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
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT bash "$script" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT bash "$script" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

# Run 4 origin models - GPU 0-3
echo "Starting Bird origin experiments with force + overgen..."
run_on_gpu 4 "${BIRD_DIR}/origin/qwen3b.sh" "${LOG_DIR}/qwen3b.log"
run_on_gpu 5 "${BIRD_DIR}/origin/qwen3-4b.sh" "${LOG_DIR}/qwen3-4b.log"
run_on_gpu 6 "${BIRD_DIR}/origin/qwen7b.sh" "${LOG_DIR}/qwen7b.log"
run_on_gpu 7 "${BIRD_DIR}/origin/qwen3-30b.sh" "${LOG_DIR}/qwen3-30b.log"

echo ""
echo "========================================================================"
echo "Bird Origin (Force + Over-Gen) started! 4 experiments running on GPU 0-3"
echo "========================================================================"
echo ""
echo "Monitor logs:"
echo "  tail -f ${LOG_DIR}/*.log"
echo ""

# Wait for all background jobs to complete
echo "Waiting for all experiments to complete..."
wait
echo "========================================================================"
echo "Bird Origin (Force + Over-Gen) completed!"
echo "========================================================================"
