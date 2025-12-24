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
BASE_DIR="eval_tmp/inference/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}"
EVAL_DIR="eval_res/evolve/${LIMIT_PREFIX}${VERSION}/${DATASET}/${METHOD_TAG}"

# Get limit argument
LIMIT_ARG=$(get_limit_arg)
RESUME_ARG=$(get_resume_arg)

# Print configuration
print_config "$MODEL_TAG" "$METHOD_TAG" "$DATASET"
echo "Output: ${BASE_DIR}"
echo "========================================================================"

mkdir -p "$BASE_DIR" "$EVAL_DIR"

# ============================================================
# Run experiments (use --M-list to load model once!)
# ============================================================
echo "PHASE 1: Running experiments..."
echo "Running M=1,2,4 T=4, K=16 (${VERSION}) - loading model once..."
python src/self_evolve/run_sql_self_evolve.py \
    --model "$MODEL_PATH" --dataset "$DATASET" --split test \
    --output "${BASE_DIR}" $LIMIT_ARG $RESUME_ARG \
    --K 16 --final-K 16 --M-list "1,2,4" --T 4 --context-window 1 \
    --temperature 0.8 --max-tokens 2048 --tp-size 1 --dtype bfloat16 --seed 42 \
    $METHOD_ARGS \
    || { echo "Error in experiment"; exit 1; }
echo "✓ Phase 1 completed"

# ============================================================
# Evaluate
# ============================================================
bash sh/multi_turn/evaluate_grid_search.sh "$BASE_DIR" "$EVAL_DIR" "${MODEL_TAG}-${VERSION}" "$DATASET"
