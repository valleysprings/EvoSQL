#!/bin/bash
# Critic Data Generation: SynSQL with qwen3-4b (origin)
# Generates debug data for critic training
set -e

# ============================================================
# Source common configuration
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../../common_config.sh"

# ============================================================
# Model-specific configuration
# ============================================================
MODEL_PATH="models/qwen3-4b"
MODEL_TAG="qwen3-4b"
METHOD_TAG="origin"
DATASET="synsql"

# 4b can run on single GPU
TP_SIZE=${TP_SIZE:-1}

# Output directories with version
BASE_DIR="eval_tmp/inference/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}"
EVAL_DIR="eval_res/evolve/${LIMIT_PREFIX}${VERSION}/${DATASET}/${METHOD_TAG}"

# Get limit argument
LIMIT_ARG=$(get_limit_arg)

# Print configuration
print_config "$MODEL_TAG" "$METHOD_TAG" "$DATASET"
echo "TP Size: ${TP_SIZE}"
echo "Output: ${BASE_DIR}"
echo "========================================================================"

mkdir -p "$BASE_DIR" "$EVAL_DIR"

# ============================================================
# Run experiments with debug enabled for critic data collection
# ============================================================
echo "PHASE 1: Running experiments with debug mode..."
echo "Running M=4 T=4, K=16 (${VERSION})..."
python src/self-evolve/run_sql_self_evolve.py \
    --model "$MODEL_PATH" --dataset "$DATASET" --split train \
    --output "${BASE_DIR}" $LIMIT_ARG \
    --K 16 --final-K 16 --M 4 --T 4 --context-window 1 \
    --temperature 0.8 --max-tokens 2048 --tp-size ${TP_SIZE} --dtype bfloat16 --seed 42 \
    --debug \
    $METHOD_ARGS \
    || { echo "Error in experiment"; exit 1; }
echo "✓ Phase 1 completed"

# ============================================================
# Evaluate
# ============================================================
bash sh/multi-turn/evaluate_grid_search.sh "$BASE_DIR" "$EVAL_DIR" "${MODEL_TAG}-${VERSION}" "$DATASET"
