#!/bin/bash
# ============================================================================
# Single-Turn Common Configuration
# ============================================================================
# Usage: source this file, then call run_single_turn MODEL DATASET ALGO
# Example:
#   source sh/single_turn/common_config.sh
#   run_single_turn qwen3-4b bird origin
# ============================================================================

# Environment defaults
export LIMIT=${LIMIT:-0}
export GPU_IDS=${GPU_IDS:-"0,1"}
export N=${N:-16}
export TEMPERATURE=${TEMPERATURE:-0.8}

# Set PYTHONPATH for src module imports
export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"

# Calculate NUM_GPUS
NUM_GPUS=$(echo $GPU_IDS | tr "," "\n" | wc -l)
export NUM_GPUS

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
        qwen3b-origin)     echo "models/Qwen2.5-Coder-3B-Instruct" ;;
        qwen7b-origin)     echo "models/Qwen2.5-Coder-7B-Instruct" ;;
        qwen3-30b-origin)  echo "models/qwen3-30b" ;;
        sql3b-origin)      echo "models/SQL3B" ;;
        sql7b-origin)      echo "models/SQL7B" ;;
        omni7b-origin)     echo "models/OmniSQL7B" ;;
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
    local OUTPUT_DIR="eval_tmp/inference/single_turn/${LIMIT_PREFIX}${MODEL}/${ALGO}/${DATASET}"

    echo "============================================================"
    echo "Single-Turn Pipeline"
    echo "============================================================"
    echo "Model:   $MODEL ($ALGO)"
    echo "Path:    $MODEL_PATH"
    echo "Dataset: $DATASET"
    echo "Output:  $OUTPUT_DIR"
    echo "GPUs:    $GPU_IDS ($NUM_GPUS)"
    echo "N:       $N"
    echo "Limit:   $LIMIT"
    echo "============================================================"

    # Build limit arg
    local LIMIT_ARG=""
    if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
        LIMIT_ARG="--limit $LIMIT"
    fi

    # Run pipeline
    python src/single_turn/run.py \
        --model "$MODEL_PATH" \
        --dataset "$DATASET" \
        --output "$OUTPUT_DIR" \
        --gpu_ids "$GPU_IDS" \
        --n "$N" \
        --temperature "$TEMPERATURE" \
        $LIMIT_ARG

    echo "============================================================"
    echo "COMPLETED: $MODEL ($ALGO) on $DATASET"
    echo "============================================================"
}

# Print config if verbose
if [ -n "$VERBOSE" ]; then
    echo "[single_turn config] LIMIT=$LIMIT, GPU_IDS=$GPU_IDS, N=$N"
fi
