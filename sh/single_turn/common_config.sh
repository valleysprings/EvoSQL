#!/bin/bash
# ============================================================================
# Single-Turn Common Configuration
# ============================================================================
# Usage: source this file, then call run_single_turn MODEL DATASET ALGO
# Example:
#   source sh/single_turn/common_config.sh
#   run_single_turn qwen3-4b bird origin
#
# Now uses unified run.py with --method single (tensor parallel)
# ============================================================================

# Environment defaults
export LIMIT=${LIMIT:-0}
export K=${K:-16}                    # Number of candidates (was N)
export TP_SIZE=${TP_SIZE:-1}         # Tensor parallel size
export DEBUG=${DEBUG:-1}

# Disable flashinfer to avoid CUDA version compatibility issues
export VLLM_USE_FLASHINFER=0

# Disable tokenizers parallelism warning after fork
export TOKENIZERS_PARALLELISM=false

# Force offline mode to avoid HuggingFace connection attempts
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Set PYTHONPATH for src module imports
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

# Compute limit prefix for output path (with trailing slash)
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
    export LIMIT_PREFIX="limit${LIMIT}/"
else
    export LIMIT_PREFIX="full/"
fi

# ============================================================================
# Model Paths
# ============================================================================
get_model_path() {
    local model="$1"
    local algo="$2"

    case "${model}-${algo}" in
        # Origin models
        qwen3-4b-origin)   echo "models/qwen3-4b" ;;
        qwen3b-origin)     echo "models/qwen2.5-coder-3b" ;;
        qwen7b-origin)     echo "models/qwen2.5-coder-7b" ;;
        qwen3-30b-origin)  echo "models/qwen3-30b" ;;
        qwen3.5-27b-origin) echo "models/qwen3.5-27b" ;;
        qwen3.5-122a10-origin) echo "models/qwen3.5-122a10" ;;
        sql-r1-3b-origin)  echo "models/sql-r1-3b" ;;
        sql-r1-7b-origin)  echo "models/sql-r1-7b" ;;
        omni7b-origin)     echo "models/omnisql-7b" ;;
        gptoss20b-origin)  echo "models/gpt-oss-20b" ;;

        # GRPO models (step 15)
        qwen3-4b-grpo)     echo "checkpoints/8GPU-qwen3-4b-GRPO-BASE/global_step_15_merged" ;;
        qwen3b-grpo)       echo "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-GRPO-BASE/global_step_15_merged" ;;
        qwen7b-grpo)       echo "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-GRPO-BASE/global_step_15_merged" ;;
        qwen3-30b-grpo)    echo "checkpoints/8GPU-qwen3-30b-GRPO-BASE/global_step_15_merged" ;;

        # DAPO models (step 15)
        qwen3-4b-dapo)     echo "checkpoints/8GPU-qwen3-4b-DAPO-BASE/global_step_15_merged" ;;
        qwen3b-dapo)       echo "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-DAPO-BASE/global_step_15_merged" ;;
        qwen7b-dapo)       echo "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DAPO-BASE/global_step_15_merged" ;;
        qwen3-30b-dapo)    echo "checkpoints/8GPU-qwen3-30b-DAPO-BASE/global_step_15_merged" ;;

        # DRGRPO models (step 15)
        qwen3-4b-drgrpo)   echo "checkpoints/8GPU-qwen3-4b-DRGRPO-BASE/global_step_15_merged" ;;
        qwen3b-drgrpo)     echo "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-DRGRPO-BASE/global_step_15_merged" ;;
        qwen7b-drgrpo)     echo "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DRGRPO-BASE/global_step_15_merged" ;;
        qwen3-30b-drgrpo)  echo "checkpoints/8GPU-qwen3-30b-DRGRPO-BASE/global_step_15_merged" ;;

        *)
            echo ""
            ;;
    esac
}

# ============================================================================
# Main Runner Function
# ============================================================================
run_single_turn() {
    local MODEL="$1"    # e.g., qwen3-4b
    local DATASET="$2"  # bird, spider-dev, spider-test
    local ALGO="$3"     # origin, grpo, dapo, drgrpo

    # Validate inputs
    if [ -z "$MODEL" ] || [ -z "$DATASET" ] || [ -z "$ALGO" ]; then
        echo "Usage: run_single_turn MODEL DATASET ALGO"
        echo "  MODEL:   qwen3-4b, qwen3b, qwen7b, qwen3-30b, sql3b, sql7b, omni7b, gptoss20b"
        echo "  DATASET: bird, spider-dev, spider-test"
        echo "  ALGO:    origin, grpo, dapo, drgrpo"
        return 1
    fi

    # Get model path
    local MODEL_PATH=$(get_model_path "$MODEL" "$ALGO")
    if [ -z "$MODEL_PATH" ]; then
        echo "ERROR: Unknown model/algo combination: $MODEL / $ALGO"
        return 1
    fi

    # Set output directory (LIMIT_PREFIX already has trailing slash)
    local OUTPUT_DIR="eval_tmp/single_turn/${LIMIT_PREFIX}${MODEL}/${ALGO}/${DATASET}"

    echo "============================================================"
    echo "Single-Turn Pipeline (via unified run.py)"
    echo "============================================================"
    echo "Model:   $MODEL ($ALGO)"
    echo "Path:    $MODEL_PATH"
    echo "Dataset: $DATASET"
    echo "Output:  $OUTPUT_DIR"
    echo "K:       $K candidates"
    echo "TP:      $TP_SIZE"
    echo "Limit:   $LIMIT"
    echo "============================================================"

    # Build optional args
    local EXTRA_ARGS=""
    if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
        EXTRA_ARGS="$EXTRA_ARGS --limit $LIMIT"
    fi
    if [ "$DEBUG" = "1" ]; then
        EXTRA_ARGS="$EXTRA_ARGS --debug"
    fi
    if [ -n "${CHUNK_SIZE:-}" ] && [ "${CHUNK_SIZE:-0}" -gt 0 ] 2>/dev/null; then
        EXTRA_ARGS="$EXTRA_ARGS --chunk-size $CHUNK_SIZE"
    fi
    if [ "${EVAL_ONLY:-0}" = "1" ]; then
        EXTRA_ARGS="$EXTRA_ARGS --eval-only"
    fi
    if [ -n "${LOG_SUFFIX:-}" ]; then
        EXTRA_ARGS="$EXTRA_ARGS --log-suffix $LOG_SUFFIX"
    fi
    if [ -n "${ENABLE_THINKING:-}" ]; then
        EXTRA_ARGS="$EXTRA_ARGS --enable-thinking $ENABLE_THINKING"
    fi

    # Run unified pipeline with --method single
    python src/run.py \
        --method single \
        --model "$MODEL_PATH" \
        --dataset "$DATASET" \
        --output "$OUTPUT_DIR" \
        --K "$K" \
        --tp-size "$TP_SIZE" \
        $EXTRA_ARGS

    echo "============================================================"
    echo "COMPLETED: $MODEL ($ALGO) on $DATASET"
    echo "============================================================"
}

# Print config if verbose
if [ -n "${VERBOSE:-}" ]; then
    echo "[single_turn config] LIMIT=$LIMIT, K=$K, TP_SIZE=$TP_SIZE"
fi
