#!/bin/bash
# Hybrid Model: 30b Generator + 4b Critic on BIRD
# Uses qwen3-30b for generation and qwen3-4b for scoring
set -e

# ============================================================
# Source common configuration
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../../common_config.sh"

# ============================================================
# Model-specific configuration
# ============================================================
GENERATOR_MODEL="models/qwen3-30b"
CRITIC_MODEL="models/qwen3-4b"
MODEL_TAG="30b-gen-4b-critic"
METHOD_TAG="origin"
DATASET="bird"

# Output directories with version
BASE_DIR="eval_tmp/inference/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}"
EVAL_DIR="eval_res/evolve/${LIMIT_PREFIX}${VERSION}/${DATASET}/${METHOD_TAG}"

# Get limit argument
LIMIT_ARG=$(get_limit_arg)

# Print configuration
echo "========================================================================"
echo "Hybrid Model Configuration:"
echo "  Generator: ${GENERATOR_MODEL}"
echo "  Critic:    ${CRITIC_MODEL}"
echo "  Dataset:   ${DATASET}"
echo "  Version:   ${VERSION}"
echo "  Method Args: ${METHOD_ARGS}"
echo "  Sample Limit: ${LIMIT} (0 = full dataset)"
echo "  Output: ${BASE_DIR}"
echo "========================================================================"

mkdir -p "$BASE_DIR" "$EVAL_DIR"

# ============================================================
# Run experiments with dual model
# Generator on tp=1, Critic on tp=1 (each on single GPU)
# ============================================================
echo "PHASE 1: Running hybrid model experiments..."
echo "Running M=1,2,4 T=4, K=16 (${VERSION}) - dual model mode..."
python src/self-evolve/run_sql_self_evolve.py \
    --model "$GENERATOR_MODEL" \
    --critic-model "$CRITIC_MODEL" \
    --dataset "$DATASET" --split dev \
    --output "${BASE_DIR}" $LIMIT_ARG \
    --K 16 --final-K 16 --M-list "1,2,4" --T 4 --context-window 1 \
    --temperature 0.8 --max-tokens 2048 --tp-size 1 --dtype bfloat16 --seed 42 \
    --debug \
    $METHOD_ARGS \
    || { echo "Error in experiment"; exit 1; }
echo "✓ Phase 1 completed"

# ============================================================
# Evaluate
# ============================================================
bash sh/multi-turn/evaluate_grid_search.sh "$BASE_DIR" "$EVAL_DIR" "${MODEL_TAG}-${VERSION}" "$DATASET"
