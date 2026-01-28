#!/bin/bash
# Grid Search: Test-Time Scaling - Generic Model Runner (drgrpo)
# Usage: bash run_model.sh <model_path> <model_tag>
set -e

# ============================================================
# Check arguments
# ============================================================
if [ $# -lt 2 ]; then
    echo "Usage: $0 <model_path> <model_tag>"
    echo "Example: $0 checkpoints/qwen3b-drgrpo qwen3b"
    exit 1
fi

MODEL_PATH="$1"
MODEL_TAG="$2"

# ============================================================
# Source common configuration
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../common_config.sh"

# ============================================================
# Model-specific configuration
# ============================================================
METHOD_TAG="drgrpo"
DATASET="spider-test"

# Output directories with version
BASE_DIR="eval_tmp/inference/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}"
EVAL_DIR="eval_res/evolve/${LIMIT_PREFIX}${VERSION}/${DATASET}/${METHOD_TAG}"

# Get limit argument
LIMIT_ARG=$(get_limit_arg)
RESUME_ARG=$(get_resume_arg)
DEBUG_ARG=$(get_debug_arg)

# Print configuration
print_config "$MODEL_TAG" "$METHOD_TAG" "$DATASET"
echo "Model Path: ${MODEL_PATH}"
echo "Output: ${BASE_DIR}"
echo "========================================================================"

mkdir -p "$BASE_DIR" "$EVAL_DIR"

# ============================================================
# Run experiments (all M values in single model load)
# ============================================================
echo "PHASE 1: Running experiments (model loaded ONCE for all M values)..."
python src/run.py \
    --model "$MODEL_PATH" --dataset "$DATASET" --split test \
    --output "${BASE_DIR}" $LIMIT_ARG $RESUME_ARG $DEBUG_ARG \
    --K 16 --M-list "1,2,4" --T 4 \
    --temperature 0.8 --max-tokens 2048 --tp-size 1 --dtype bfloat16 --seed 42 \
    $METHOD_ARGS \
    || { echo "Error in experiments"; exit 1; }
echo "✓ Phase 1 completed (all M values)"
