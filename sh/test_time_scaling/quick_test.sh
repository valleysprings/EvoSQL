#!/bin/bash
# Quick test with limited samples to verify everything works
# Runs on a small subset (100 samples) with fewer iterations

set -e

# ============================================================
# Version Selector
# ============================================================
# VERSION: v1 / v2 / v3 (default: v3)
#
# 用法示例:
#   VERSION=v3 bash quick_test.sh
#   VERSION=v1 bash quick_test.sh
# ============================================================
VERSION=${VERSION:-v3}

# Version-specific arguments
case $VERSION in
    v1)
        METHOD_ARGS="--method v1"
        ;;
    v2)
        METHOD_ARGS="--method v2"
        ;;
    v3)
        METHOD_ARGS="--method v3"
        ;;
    v3-fast)
        METHOD_ARGS="--method v3 --no-verifier"
        ;;
    *)
        echo "Unknown VERSION: $VERSION (use: v1, v2, v3, v3-fast)"
        exit 1
        ;;
esac

echo "=========================================="
echo "Quick Test: Qwen 3B on Spider Dev (100 samples)"
echo "=========================================="
echo "Version: ${VERSION}"
echo "Method Args: ${METHOD_ARGS}"
echo "=========================================="

export CUDA_VISIBLE_DEVICES=0

MODEL_PATH="models/Qwen2.5-Coder-3B-Instruct"
DATASET="spider"
SPLIT="dev"

# Reduced parameters for quick testing
K=4        # Fewer rollouts (except final)
FINAL_K=8  # Final rollouts
M=2        # Fewer samples
T=2        # Only 2 iterations (0, 1)
LIMIT=100  # Only 100 samples

# Calculate LIMIT_PREFIX
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi

OUTPUT_DIR="results/test_time_scaling/quick_test/${VERSION}"
mkdir -p logs/test_time_scaling/${LIMIT_PREFIX}
LOG_FILE="logs/test_time_scaling/${LIMIT_PREFIX}quick_test_${VERSION}_$(date +'%Y%m%d_%H%M%S').log"

echo "Running quick test..."
echo "This will process only 100 samples with K=4, Final K=8, M=2, T=2"
echo "Output: $OUTPUT_DIR"
echo ""

python src/self-evolve/run_sql_self_evolve.py \
    --model "$MODEL_PATH" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --output "$OUTPUT_DIR" \
    --limit $LIMIT \
    --K $K \
    --final-K $FINAL_K \
    --M $M \
    --T $T \
    --context-window 1 \
    --temperature 0.8 \
    --max-tokens 2048 \
    --tp-size 1 \
    --dtype "bfloat16" \
    --seed 42 \
    $METHOD_ARGS \
    2>&1 | tee "$LOG_FILE"

echo ""
echo "=========================================="
echo "Quick Test Completed!"
echo "Results: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
echo ""
echo "Check metrics.jsonl to see if mean_acc improves across iterations"
echo "=========================================="
