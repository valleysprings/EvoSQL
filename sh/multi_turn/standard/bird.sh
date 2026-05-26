#!/bin/bash
# Grid Search: Test-Time Scaling - Generic Model Runner (origin)
# Usage: bash run_model.sh <model_path> <model_tag>
set -e

# ============================================================
# Check arguments
# ============================================================
if [ $# -lt 2 ]; then
    echo "Usage: $0 <model_path> <model_tag>"
    echo "Example: $0 models/gpt-oss-20b gptoss20b"
    exit 1
fi

MODEL_PATH="$1"
MODEL_TAG="$2"

# ============================================================
# Source common configuration
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

# ============================================================
# Model-specific configuration
# ============================================================
METHOD_TAG="origin"
DATASET="bird"

# Output directories with version
BASE_DIR="eval_tmp/${LIMIT_PREFIX}${RUN_LABEL}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}"
if [ -n "${LOG_SUFFIX:-}" ]; then
    BASE_DIR="${BASE_DIR}/${LOG_SUFFIX}"
fi

# Append shard suffix if sharding is active
if [ -n "$SHARD_ID" ] && [ -n "$NUM_SHARDS" ]; then
    BASE_DIR="${BASE_DIR}/shard_${SHARD_ID}"
fi

# Get limit argument
LIMIT_ARG=$(get_limit_arg)
RESUME_FROM_ELICIT_ARG=$(get_resume_from_elicit_arg)
EVAL_ONLY_ARG=$(get_eval_only_arg)
BEST_OF_K_RERANK_ARG=$(get_best_of_k_rerank_arg)
DEBUG_ARG=$(get_debug_arg)
LOG_SUFFIX_ARG=$(get_log_suffix_arg)
ENABLE_THINKING_ARG=$(get_enable_thinking_arg)
MODEL_TAG_ARG="--model-tag ${MODEL_TAG}"
TEACHER_ARGS_LOCAL=${TEACHER_ARGS:-}
CRITIC_ARGS_LOCAL=${CRITIC_ARGS:-}

# Print configuration
print_config "$MODEL_TAG" "$METHOD_TAG" "$DATASET"
echo "Model Path: ${MODEL_PATH}"
echo "Output: ${BASE_DIR}"
echo "========================================================================"

mkdir -p "$BASE_DIR"

# ============================================================
# Run experiments (use --M-list to load model once!)
# ============================================================
echo "PHASE 1: Running experiments..."
EXP_T=${EXP_T:-4}
EXP_M_LIST=${EXP_M_LIST:-"1,2,4"}
SHARD_ARGS=""
if [ -n "$SHARD_ID" ] && [ -n "$NUM_SHARDS" ]; then
    SHARD_ARGS="--shard-id $SHARD_ID --num-shards $NUM_SHARDS"
fi
if [ "$INFERENCE_ONLY" = "1" ]; then
    SHARD_ARGS="$SHARD_ARGS --inference-only"
fi
if [ "$EVAL_ONLY" = "1" ]; then
    SHARD_ARGS="$SHARD_ARGS $EVAL_ONLY_ARG $BEST_OF_K_RERANK_ARG"
fi
if [ -n "$NUM_WORKERS" ] && [ "$NUM_WORKERS" -gt 0 ] 2>/dev/null; then
    SHARD_ARGS="$SHARD_ARGS --num-workers $NUM_WORKERS"
fi
if [ -n "$CHUNK_SIZE" ] && [ "$CHUNK_SIZE" -gt 0 ] 2>/dev/null; then
    SHARD_ARGS="$SHARD_ARGS --chunk-size $CHUNK_SIZE"
fi
echo "Running M=${EXP_M_LIST} T=${EXP_T}, K=${K} (${VERSION}) - loading model once..."
python src/run.py \
    --model "$MODEL_PATH" --dataset "$DATASET" --split dev \
    $MODEL_TAG_ARG \
    --output "${BASE_DIR}" $LIMIT_ARG $RESUME_FROM_ELICIT_ARG $DEBUG_ARG \
    --K "${K}" --M-list "${EXP_M_LIST}" --T ${EXP_T} \
    --tp-size ${TP_SIZE:-1} --dtype bfloat16 --seed 42 \
    $SHARD_ARGS $METHOD_ARGS $TEACHER_ARGS_LOCAL $CRITIC_ARGS_LOCAL $LOG_SUFFIX_ARG $ENABLE_THINKING_ARG \
    || { echo "Error in experiment"; exit 1; }
echo "✓ Phase 1 completed"
