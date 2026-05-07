#!/bin/bash
# ============================================================================
# Single-Turn Common Configuration
# ============================================================================
# Usage: source this file, then call run_single_turn MODEL DATASET ALGO
# Example:
#   source sh/single_turn/common_config.sh
#   run_single_turn qwen3-4b bird base
#
# Now uses unified run.py with --method single (tensor parallel)
# ============================================================================

_TTS2_SINGLE_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_TTS2_PROJECT_ROOT="$(cd "${_TTS2_SINGLE_COMMON_DIR}/../.." && pwd)"

_tts2_export_if_set() {
    local env_name
    for env_name in "$@"; do
        if [ -n "${!env_name+x}" ]; then
            export "$env_name"
        fi
    done
}

_tts2_auto_rlaunch_from_common() {
    local caller_script="${1:-}"
    shift || true

    if [ "${BAKA_RLAUNCH_JOB:-0}" = "1" ]; then
        # shellcheck disable=SC1091
        source "${_TTS2_PROJECT_ROOT}/sh/aux/launcher_common.sh"
        ensure_8gpu_launcher "${caller_script:-${BASH_SOURCE[0]}}" "$@"
        return 0
    fi
    if [ -z "$caller_script" ] || [ "$caller_script" = "${BASH_SOURCE[0]}" ] || [ ! -f "$caller_script" ]; then
        return 0
    fi

    local is_training_entry=0
    case "$caller_script" in
        */training/*) is_training_entry=1 ;;
    esac

    # Default: submit inference scripts to rlaunch. Use LOCAL_DEBUG=1 or
    # TTS2_AUTO_RLAUNCH=0 when intentionally debugging on the current machine.
    # Training entrypoints always submit unless already inside an rlaunch job.
    if [ "$is_training_entry" != "1" ]; then
        case "${TTS2_AUTO_RLAUNCH:-1}" in
            0|false|False|FALSE|no|No|NO|off|Off|OFF)
                return 0
                ;;
        esac
        case "${TTS2_LOCAL_DEBUG:-${LOCAL_DEBUG:-0}}" in
            1|true|True|TRUE|yes|Yes|YES|on|On|ON)
                return 0
                ;;
        esac
    fi

    # Centralized default for inference and training entrypoints.
    # shellcheck disable=SC1091
    source "${_TTS2_PROJECT_ROOT}/sh/aux/launcher_common.sh"
    ensure_8gpu_launcher "$caller_script" "$@"
}

# Environment defaults
export LIMIT=${LIMIT:-0}
export K=${K:-16}                    # Number of candidates (was N)
export TP_SIZE=${TP_SIZE:-1}         # Tensor parallel size
export DEBUG=${DEBUG:-1}
export SINGLE_TURN_MODE=${SINGLE_TURN_MODE:-single}  # single / exec-single-sql / exec-cluster
export SINGLE_TURN_T=${SINGLE_TURN_T:-${EXP_T:-2}}
export SINGLE_TURN_M=${SINGLE_TURN_M:-1}
export SINGLE_TURN_CLUSTER_M=${SINGLE_TURN_CLUSTER_M:-4}
_tts2_export_if_set \
    TTS2_AUTO_RLAUNCH TTS2_LOCAL_DEBUG TTS2_RLAUNCH_FORWARD_ENV LOCAL_DEBUG CHUNK_SIZE DELAY DATASET EVAL_ONLY \
    LOG_SUFFIX ENABLE_THINKING TRAIN_DATASET STAGE_DIR MODEL_GROUP MODEL_SELECTOR MODEL MODELS STEP GPU_GROUPS AUTO_MERGE \
    SDPO_CHECKPOINT_BASE FULL_CHECKPOINT_ROOT LORA_CHECKPOINT_ROOT CHECKPOINT_ROOT MERGED_ROOT DTYPE DEVICE_MAP OVERWRITE

# Disable flashinfer to avoid CUDA version compatibility issues
export VLLM_USE_FLASHINFER=0

# Disable tokenizers parallelism warning after fork
export TOKENIZERS_PARALLELISM=false

# Disable W&B for single-turn inference scripts by default.
export WANDB_INFERENCE_LOG="${WANDB_INFERENCE_LOG:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

# Force offline mode to avoid HuggingFace connection attempts
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Set PYTHONPATH for src module imports
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

_tts2_auto_rlaunch_from_common "${BASH_SOURCE[1]:-}" "$@"

# Compute limit prefix for output path (with trailing slash)
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
    export LIMIT_PREFIX="limit${LIMIT}/"
else
    export LIMIT_PREFIX="full/"
fi

get_single_turn_method_args() {
    case "${SINGLE_TURN_MODE:-single}" in
        single)
            echo "--method single"
            ;;
        exec-single-sql)
            echo "--method self-evolve --prompt-style exec --T ${SINGLE_TURN_T:-2} --M ${SINGLE_TURN_M:-1} --M-list ${SINGLE_TURN_M:-1} --single-turn-log-root"
            ;;
        exec-cluster)
            echo "--method self-evolve --prompt-style exec --use-cluster-mode --T ${SINGLE_TURN_T:-2} --M ${SINGLE_TURN_CLUSTER_M:-4} --M-list ${SINGLE_TURN_CLUSTER_M:-4} --single-turn-log-root"
            ;;
        *)
            echo "ERROR: Unknown SINGLE_TURN_MODE=${SINGLE_TURN_MODE}" >&2
            echo "Valid options: single, exec-single-sql, exec-cluster" >&2
            return 1
            ;;
    esac
}

get_single_turn_log_suffix() {
    local mode="${SINGLE_TURN_MODE:-single}"
    local extra="${LOG_SUFFIX:-}"
    if [ "$mode" = "single" ]; then
        echo "$extra"
    elif [ -n "$extra" ]; then
        echo "${mode}-${extra}"
    else
        echo "$mode"
    fi
}

SINGLE_TURN_METHOD_ARGS="$(get_single_turn_method_args)"
SINGLE_TURN_LOG_SUFFIX="$(get_single_turn_log_suffix)"
export SINGLE_TURN_METHOD_ARGS SINGLE_TURN_LOG_SUFFIX

# ============================================================================
# Model Paths
# ============================================================================
get_model_path() {
    local model="$1"
    local algo="$2"

    case "${model}-${algo}" in
        # Base models
        qwen3-4b-base)   echo "models/qwen3-4b" ;;
        qwen3b-base)     echo "models/qwen2.5-coder-3b" ;;
        qwen7b-base)     echo "models/qwen2.5-coder-7b" ;;
        qwen3-30b-base)  echo "models/qwen3-30b" ;;
        qwen3.5-27b-base) echo "models/qwen3.5-27b" ;;
        qwen3.5-122a10-base) echo "models/qwen3.5-122a10" ;;
        sql-r1-3b-base)  echo "models/sql-r1-3b" ;;
        sql-r1-7b-base)  echo "models/sql-r1-7b" ;;
        omni7b-base)     echo "models/omnisql-7b" ;;
        gptoss20b-base)  echo "models/gpt-oss-20b" ;;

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
    local ALGO="$3"     # base, grpo, dapo, drgrpo

    # Validate inputs
    if [ -z "$MODEL" ] || [ -z "$DATASET" ] || [ -z "$ALGO" ]; then
        echo "Usage: run_single_turn MODEL DATASET ALGO"
        echo "  MODEL:   qwen3-4b, qwen3b, qwen7b, qwen3-30b, sql3b, sql7b, omni7b, gptoss20b"
        echo "  DATASET: bird, spider-dev, spider-test"
        echo "  ALGO:    base, grpo, dapo, drgrpo"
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
    if [ -n "${SINGLE_TURN_LOG_SUFFIX:-}" ]; then
        OUTPUT_DIR="${OUTPUT_DIR}/${SINGLE_TURN_LOG_SUFFIX}"
    fi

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
    echo "Mode:    ${SINGLE_TURN_MODE}"
    echo "Args:    ${SINGLE_TURN_METHOD_ARGS}"
    echo "Tag:     ${SINGLE_TURN_LOG_SUFFIX:-<none>}"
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
    if [ -n "${SINGLE_TURN_LOG_SUFFIX:-}" ]; then
        EXTRA_ARGS="$EXTRA_ARGS --log-suffix $SINGLE_TURN_LOG_SUFFIX"
    fi
    if [ -n "${ENABLE_THINKING:-}" ]; then
        EXTRA_ARGS="$EXTRA_ARGS --enable-thinking $ENABLE_THINKING"
    fi

    # Run unified pipeline with --method single
    python src/run.py \
        $SINGLE_TURN_METHOD_ARGS \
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
    echo "[single_turn config] LIMIT=$LIMIT, K=$K, TP_SIZE=$TP_SIZE, SINGLE_TURN_MODE=$SINGLE_TURN_MODE, SINGLE_TURN_LOG_SUFFIX=${SINGLE_TURN_LOG_SUFFIX:-<none>}"
fi
