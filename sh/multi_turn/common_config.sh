#!/bin/bash
# ============================================================
# Common Configuration for Test-Time Scaling Experiments
# ============================================================
# 所有实验脚本都应该 source 这个文件
#
# Usage in experiment scripts:
#   source "$(dirname "${BASH_SOURCE[0]}")/../../../common_config.sh"
#   或
#   source "${SCRIPT_DIR}/common_config.sh"
# ============================================================

_TTS2_MULTI_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_TTS2_PROJECT_ROOT="$(cd "${_TTS2_MULTI_COMMON_DIR}/../.." && pwd)"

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

# ============================================================
# VERSION SELECTOR - 在这里统一选择版本
# ============================================================
# VERSION: self-evolve / co-evolve / adaptive (recommended: co-evolve)
#
#   self-evolve     - Generator-only multi-round refinement with execution info
#                     基于执行结果选择候选，prompt 包含执行信息
#
#   co-evolve       - Critic-guided multi-round co-evolution (RECOMMENDED)
#                     分解式 elicit + 一致性路由 + 控制式 evolution + LLM verifier
#
#   adaptive        - Co-evolve with Experience mode (--use-experience)
#                     Critic 先评估难度，动态决策生成策略，经验跨轮累积
#                     Maps to: --method co-evolve --use-experience
#
# ============================================================
VERSION=${VERSION:-co-evolve}

# ============================================================
# COMMON PARAMETERS
# ============================================================
# Set defaults only if not already set (allows scripts to override before sourcing)
: ${LIMIT:=0}        # 样本数限制 (0 = full dataset)
: ${K:=16}           # 候选数
: ${DELAY:=0}          # 延迟启动秒数
: ${RESUME:=0}        # 断点续跑 (1 = resume from checkpoint)
: ${DEBUG:=0}          # 调试模式 (1 = enable debug)
: ${EVAL_ONLY:=0}      # 只运行评估 (1 = skip inference/model loading)
: ${NUM_WORKERS:=32}   # SQL execution workers
: ${EXP_T:=1}          # 实验轮数
: ${EXP_M_LIST:="1"}  # M 值列表
: ${CHUNK_SIZE:=200}    # 分块大小
: ${PROMPT_STYLE:=exec}  # Prompt 风格 (exec/no_exec, for self-evolve)
: ${TEACHER_MODE:=env}   # Teacher mode for co-evolve experiments: env / gold

# Disable tokenizers parallelism to avoid fork warnings with ProcessPoolExecutor
export TOKENIZERS_PARALLELISM=false

# Disable W&B for multi-turn inference scripts by default.
export WANDB_INFERENCE_LOG="${WANDB_INFERENCE_LOG:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

# Disable HuggingFace online checks (for custom architectures like gpt-oss)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Disable FlashInfer sampler to avoid compilation issues
export VLLM_USE_FLASHINFER_SAMPLER=0

# ============================================================
# CUDA Configuration (for dev machines without system CUDA)
# ============================================================
if [ -n "${CONDA_PREFIX:-}" ]; then
    # Set CUDA_HOME for nvcc
    export CUDA_HOME="$CONDA_PREFIX"
    export CUDA_PATH="$CONDA_PREFIX"

    # Add CUDA libraries to library path for linking
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/stubs:${LD_LIBRARY_PATH:-}"
    export LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/stubs:${LIBRARY_PATH:-}"
fi

# Export for child processes
export VERSION LIMIT K DELAY RESUME EVAL_ONLY NUM_WORKERS DEBUG EXP_T EXP_M_LIST CHUNK_SIZE PROMPT_STYLE TEACHER_MODE
_tts2_export_if_set \
    TTS2_AUTO_RLAUNCH TTS2_LOCAL_DEBUG TTS2_RLAUNCH_FORWARD_ENV LOCAL_DEBUG RUN_FAMILY TP_SIZE DATASET LOG_SUFFIX ENABLE_THINKING \
    TRAIN_DATASET STAGE_DIR MODEL_GROUP MODEL_SELECTOR MODEL MODELS STEP GPU_GROUPS AUTO_MERGE \
    SDPO_CHECKPOINT_BASE FULL_CHECKPOINT_ROOT LORA_CHECKPOINT_ROOT CHECKPOINT_ROOT MERGED_ROOT DTYPE DEVICE_MAP OVERWRITE \
    WANDB_INFERENCE_LOG WANDB_MODE WANDB_DISABLED WANDB_SILENT WANDB_PROJECT WANDB_ENTITY
_tts2_auto_rlaunch_from_common "${BASH_SOURCE[1]:-}" "$@"

VERSION_CANONICAL="$VERSION"
export VERSION_CANONICAL

# ============================================================
# VERSION-SPECIFIC ARGUMENTS
# ============================================================
get_method_args() {
    case $VERSION_CANONICAL in
        self-evolve)
            # Self-evolve (PROMPT_STYLE: exec / no_exec, default: no_exec)
            echo "--method self-evolve --prompt-style ${PROMPT_STYLE:-no_exec}"
            ;;
        co-evolve)
            # Co-evolve with LLM critic
            echo "--method co-evolve"
            ;;
        adaptive)
            # Adaptive = co-evolve with experience mode
            echo "--method co-evolve --use-experience"
            ;;
        *)
            echo "Unknown VERSION: $VERSION" >&2
            echo "Valid options: self-evolve, co-evolve, adaptive" >&2
            exit 1
            ;;
    esac
}

# Get method args
METHOD_ARGS=$(get_method_args)

get_teacher_args() {
    if [ "${TEACHER_MODE:-env}" = "gold" ]; then
        echo "--training --use-gold-answer-for-teacher"
    else
        echo ""
    fi
}

TEACHER_ARGS=$(get_teacher_args)

get_run_label() {
    local version_label="$VERSION_CANONICAL"
    if [ "$VERSION_CANONICAL" = "self-evolve" ]; then
        version_label="self-evolve_${PROMPT_STYLE}"
    elif [ "$VERSION_CANONICAL" = "adaptive" ]; then
        version_label="co-evolve-adaptive"
    fi
    if [ "${TEACHER_MODE:-env}" = "gold" ]; then
        echo "${version_label}-gold"
    else
        echo "${version_label}"
    fi
}

RUN_LABEL=$(get_run_label)
export TEACHER_ARGS RUN_LABEL

# ============================================================
# HELPER FUNCTIONS
# ============================================================

# Print configuration header
print_config() {
    local model_name=${1:-"unknown"}
    local method_name=${2:-"unknown"}
    local dataset=${3:-"unknown"}

    echo "========================================================================"
    echo "Model: ${model_name} | Training: ${method_name}"
    echo "Dataset: ${dataset}"
    echo "Version: ${VERSION_CANONICAL}"
    echo "Method Args: ${METHOD_ARGS}"
    echo "Teacher Mode: ${TEACHER_MODE}"
    echo "Pairwise Reward: src/config/evolve_config.yaml pairwise_reward.enabled"
    echo "Sample Limit: ${LIMIT} (0 = full dataset)"
    echo "K: ${K}"
    echo "Resume: ${RESUME} (1 = resume from checkpoint)"
    echo "Eval Only: ${EVAL_ONLY} (1 = skip inference/model loading)"
    echo "Num Workers: ${NUM_WORKERS}"
    if [ -n "$LIMIT_PREFIX" ]; then
        echo "Output Prefix: ${LIMIT_PREFIX}"
    fi
    echo "========================================================================"
}

# Get output directory with version prefix
get_output_dir() {
    local base_dir=$1
    echo "${base_dir}/${RUN_LABEL}"
}

# Get LIMIT argument
get_limit_arg() {
    if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
        echo "--limit $LIMIT"
    else
        echo ""
    fi
}

# Get RESUME argument
get_resume_arg() {
    if [ "$RESUME" = "1" ] 2>/dev/null; then
        echo "--resume"
    else
        echo ""
    fi
}

# Get EVAL_ONLY argument
get_eval_only_arg() {
    if [ "$EVAL_ONLY" = "1" ] 2>/dev/null; then
        echo "--eval-only"
    else
        echo ""
    fi
}

# Get DEBUG argument
get_debug_arg() {
    if [ "$DEBUG" = "1" ] 2>/dev/null; then
        echo "--debug"
    else
        echo ""
    fi
}

# Get LOG_SUFFIX argument
get_log_suffix_arg() {
    if [ -n "$LOG_SUFFIX" ]; then
        echo "--log-suffix $LOG_SUFFIX"
    else
        echo ""
    fi
}

# Get ENABLE_THINKING argument
get_enable_thinking_arg() {
    if [ -n "$ENABLE_THINKING" ]; then
        echo "--enable-thinking $ENABLE_THINKING"
    else
        echo ""
    fi
}

# Get output prefix based on LIMIT
# When LIMIT > 0, adds "limit${LIMIT}/" between base path and VERSION
# When LIMIT = 0, adds "full/" (full dataset)
get_limit_prefix() {
    if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
        echo "limit${LIMIT}/"
    else
        echo "full/"
    fi
}

# Export LIMIT_PREFIX for use in scripts
LIMIT_PREFIX=$(get_limit_prefix)
export LIMIT_PREFIX

# ============================================================
# MODEL DEFINITIONS
# ============================================================
# Origin models: "model_path|model_tag"
ORIGIN_MODELS=(
    "models/qwen2.5-coder-3b|qwen2.5-coder-3b"
    "models/qwen2.5-coder-7b|qwen2.5-coder-7b"
    "models/qwen3-4b|qwen3-4b"
    "models/qwen3-30b|qwen3-30b"
    "models/sql-r1-3b|sql-r1-3b"
    "models/sql-r1-7b|sql-r1-7b"
    "models/omnisql-7b|omnisql-7b"
    "models/gpt-oss-20b|gpt-oss-20b"
)

# ============================================================
# PRINT LOADED MESSAGE
# ============================================================
if [ -n "${VERBOSE:-}" ]; then
    echo "[common_config] VERSION=${VERSION}, LIMIT=${LIMIT}, K=${K}, METHOD_ARGS=${METHOD_ARGS}, TEACHER_MODE=${TEACHER_MODE}, RUN_LABEL=${RUN_LABEL}"
fi
