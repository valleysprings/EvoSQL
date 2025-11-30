#!/bin/bash
# Grid Search: Test-Time Scaling - qwen7b (drgrpo)
set -e

# ============================================================
# Source common configuration
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../../common_config.sh"

# ============================================================
# Model-specific configuration
# ============================================================
MODEL_PATH="checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DRGRPO-BASE/global_step_15_merged"
MODEL_TAG="qwen7b"
METHOD_TAG="drgrpo"
DATASET="spider-test"

# Output directories with version
BASE_DIR="results/test_time_scaling/grid_search/${VERSION}/${METHOD_TAG}/${MODEL_TAG}"
EVAL_DIR="eval_res/${DATASET}-evolve/${VERSION}/${METHOD_TAG}"

# Get limit argument
LIMIT_ARG=$(get_limit_arg)

# Print configuration
print_config "$MODEL_TAG" "$METHOD_TAG" "$DATASET"
echo "Output: ${BASE_DIR}"
echo "========================================================================"

mkdir -p "$BASE_DIR" "$EVAL_DIR"

# ============================================================
# Run experiments
# ============================================================
echo "PHASE 1: Running experiments..."
for M in 1 2 4; do
    echo "Running M=$M, T=4, K=16 (${VERSION})..."
    python src/self-evolve/run_sql_self_evolve.py \
        --model "$MODEL_PATH" --dataset "$DATASET" --split test \
        --output "${BASE_DIR}/M${M}_T4_K16" $LIMIT_ARG \
        --K 16 --final-K 16 --M $M --T 4 --context-window 1 \
        --temperature 0.8 --max-tokens 2048 --tp-size 1 --dtype bfloat16 --seed 42 \
        $METHOD_ARGS \
        || { echo "Error in M=$M experiment"; exit 1; }
    echo "✓ M=$M completed"
done
echo "✓ Phase 1 completed"

# ============================================================
# Evaluate
# ============================================================
bash sh/test_time_scaling/evaluate_grid_search.sh "$BASE_DIR" "$EVAL_DIR" "${MODEL_TAG}-${VERSION}" "$DATASET"
