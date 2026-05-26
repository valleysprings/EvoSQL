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
# VERSION: self-evolve / co-evolve (recommended: co-evolve)
#
#   self-evolve     - Generator-only multi-round refinement with execution info
#                     基于执行结果选择候选，prompt 包含执行信息
#
#   co-evolve       - Critic-guided multi-round co-evolution (RECOMMENDED)
#                     分解式 elicit + 一致性路由 + 控制式 evolution + LLM verifier
#
# ============================================================
VERSION=${VERSION:-co-evolve}

# ============================================================
# CRITIC MODE SELECTOR - 在这里选择 Critic 模式
# ============================================================
# CRITIC_MODE: no-group / group / group-cluster-no-score / group-cluster-score / pairwise-reward
#
#   no-group              - Score each SQL individually
#   group                 - Batch scoring in one prompt (RECOMMENDED, default)
#   group-cluster-no-score - Cluster ranking/elimination only; skip per-round numeric scoring
#   group-cluster-score   - Batch score cluster representatives, then propagate scores to cluster members
#   pairwise-reward       - Pairwise reward model reranking over cluster representatives
#
# Note: Detailed config in src/config/evolve_config.yaml
# ============================================================

# ============================================================
# ADDITIONAL FLAGS
# ============================================================

# Self-Evolve specific flags
: ${PROMPT_STYLE:=no_exec}           # Prompt style: exec (with execution info) / no_exec
: ${USE_CLUSTER_MODE_SELF:=false} # Cluster-based selection for self-evolve

# Co-Evolve specific flags
: ${TEACHER_MODE:=env}            # Teacher mode: env (execution feedback) / gold (with gold answer)
: ${CRITIC_MODE:=no-group}  # Critic mode: no-group / group / group-cluster-no-score / group-cluster-score / pairwise-reward
: ${CRITIC_PROMPT:=1_score}       # Critic prompt: 1_score (s ingle score) / 4_score (4 dimensions)
: ${CO_EVOLVE_CRITIC_IN_RUN_LABEL:=0}  # Put critic type in RUN_LABEL, e.g. co-evolve_group-cluster-no-score

# ============================================================
# COMMON PARAMETERS
# ============================================================
# Set defaults only if not already set (allows scripts to override before sourcing)
: ${LIMIT:=0}        # 样本数限制 (0 = full dataset)
: ${K:=16}           # 候选数
: ${DELAY:=0}          # 延迟启动秒数
: ${RESUME:=0}  # 兼容旧入口，等价于 RESUME_FROM_ELICIT
: ${RESUME_FROM_ELICIT:=0}  # Resume is disabled in this common config.
: ${DEBUG:=0}          # 调试模式 (1 = enable debug)
: ${EVAL_ONLY:=0}      # 只运行评估 (1 = skip inference/model loading)
: ${BEST_OF_K_RERANK:=1}  # Eval-only 时加载模型重跑 BestOfK rerank (topk + distinct)
: ${NUM_WORKERS:=32}   # SQL execution workers
: ${EXP_T:=3}          # 实验轮数
: ${EXP_M_LIST:="1"}  # M 值列表
: ${CHUNK_SIZE:=200}    # 分块大小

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
export VERSION LIMIT K DELAY RESUME RESUME_FROM_ELICIT EVAL_ONLY BEST_OF_K_RERANK NUM_WORKERS DEBUG EXP_T EXP_M_LIST CHUNK_SIZE PROMPT_STYLE USE_CLUSTER_MODE_SELF TEACHER_MODE CRITIC_MODE CRITIC_PROMPT CO_EVOLVE_CRITIC_IN_RUN_LABEL
_tts2_export_if_set \
    TTS2_AUTO_RLAUNCH TTS2_LOCAL_DEBUG TTS2_RLAUNCH_FORWARD_ENV LOCAL_DEBUG RUN_FAMILY TP_SIZE DATASET LOG_SUFFIX ENABLE_THINKING \
    TTS2_CRITIC_MODEL \
    TTS2_BESTOFK_CONTEXT_K TTS2_BESTOFK_TEMPERATURE TTS2_BESTOFK_MAX_TOKENS TTS2_BESTOFK_EXACT_HEURISTIC TTS2_BESTOFK_EXACT_HEURISTIC_MAX_RANK TTS2_BESTOFK_REQUIRE_CANDIDATE_1_FATAL_ERROR TTS2_BESTOFK_REQUIRE_FATAL TTS2_BESTOFK_NO_SCHEMA_ABLATION \
    TTS2_CLUSTER_CRITIC_MAX_CLUSTERS TTS2_CLUSTER_CRITIC_MAX_SQL_VARIANTS TTS2_CLUSTER_CRITIC_MAX_SCHEMA_CHARS TTS2_CLUSTER_CRITIC_MAX_PRIOR_SUMMARY_CHARS TTS2_CLUSTER_CRITIC_MAX_TOKENS TTS2_CLUSTER_CRITIC_MIN_ERROR_CLUSTERS \
    TTS2_CLUSTER_AGG_MAX_SQL_VARIANTS TTS2_CLUSTER_AGG_MAX_SCHEMA_CHARS TTS2_CLUSTER_AGG_MAX_TOKENS TTS2_EXPERIENCE_ROUTER_MAX_TOKENS \
    TTS2_CRITIC_MISSING_EVAL_SCORE \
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
            local args="--method self-evolve --prompt-style ${PROMPT_STYLE:-no_exec}"
            case "${USE_CLUSTER_MODE_SELF:-false}" in
                1|true|True|TRUE|yes|Yes|YES|on|On|ON)
                    args="$args --use-cluster-mode"
                    ;;
            esac
            echo "$args"
            ;;
        co-evolve)
            # Co-evolve with LLM critic (critic mode configured via CRITIC_MODE)
            echo "--method co-evolve"
            ;;
        *)
            echo "Unknown VERSION: $VERSION" >&2
            echo "Valid options: self-evolve, co-evolve" >&2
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

get_critic_args() {
    if [ "$VERSION_CANONICAL" != "co-evolve" ]; then
        echo ""
        return 0
    fi

    local args=""
    case "${CRITIC_MODE:-group}" in
        no-group)
            # Score each SQL individually (use_group_critic=false in config)
            args="--disable-group-critic --group-critic-prompt ${CRITIC_PROMPT:-1_score}"
            ;;
        group)
            # Batch scoring (use_group_critic=true, use_cluster_mode=false)
            args="--group-critic-prompt ${CRITIC_PROMPT:-1_score}"
            ;;
        group-cluster-no-score)
            # Cluster ranking/elimination mode; no numeric per-round critic scoring.
            args="--use-cluster-mode --cluster-no-score --group-critic-prompt ${CRITIC_PROMPT:-1_score}"
            ;;
        group-cluster-score)
            # Score cluster representatives in a group prompt, then propagate scores to cluster members.
            args="--use-cluster-mode --group-critic-prompt ${CRITIC_PROMPT:-1_score}"
            ;;
        pairwise-reward)
            # Pairwise reward model reranking over cluster representatives.
            args="--use-cluster-mode --pairwise-reward --group-critic-prompt ${CRITIC_PROMPT:-1_score}"
            ;;
        *)
            echo "Unknown CRITIC_MODE: $CRITIC_MODE" >&2
            echo "Valid options: no-group, group, group-cluster-no-score, group-cluster-score, pairwise-reward" >&2
            exit 1
            ;;
    esac
    echo "$args"
}

CRITIC_ARGS=$(get_critic_args)

get_critic_log_suffix() {
    if [ "$VERSION_CANONICAL" != "co-evolve" ]; then
        echo ""
        return 0
    fi

    local mode="${CRITIC_MODE:-group}"
    local prompt="${CRITIC_PROMPT:-}"

    case "$mode" in
        group-cluster-no-score|pairwise-reward)
            echo "$mode"
            ;;
        no-group|group|group-cluster-score)
            if [ -n "$prompt" ]; then
                echo "${mode}-${prompt}"
            else
                echo "$mode"
            fi
            ;;
        *)
            if [ -n "$prompt" ]; then
                echo "${mode}-${prompt}"
            else
                echo "$mode"
            fi
            ;;
    esac
}

CRITIC_LOG_SUFFIX=$(get_critic_log_suffix)
export CRITIC_LOG_SUFFIX

get_run_label() {
    local version_label="$VERSION_CANONICAL"
    if [ "$VERSION_CANONICAL" = "self-evolve" ]; then
        version_label="self-evolve_${PROMPT_STYLE}"
        case "${USE_CLUSTER_MODE_SELF:-false}" in
            1|true|True|TRUE|yes|Yes|YES|on|On|ON)
                version_label="${version_label}_cluster"
                ;;
        esac
    elif [ "$VERSION_CANONICAL" = "co-evolve" ]; then
        case "${CO_EVOLVE_CRITIC_IN_RUN_LABEL:-0}" in
            1|true|True|TRUE|yes|Yes|YES|on|On|ON)
                version_label="co-evolve_${CRITIC_LOG_SUFFIX:-${CRITIC_MODE:-group}}"
                ;;
        esac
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
export TEACHER_ARGS CRITIC_ARGS RUN_LABEL

# ============================================================
# HELPER FUNCTIONS
# ============================================================

# Print critic configuration from evolve_config.yaml
print_critic_config() {
    local config_file="${_TTS2_PROJECT_ROOT}/src/config/evolve_config.yaml"

    # Determine active mode from runtime selector, not YAML defaults.
    local active_mode
    case "${CRITIC_MODE:-group}" in
        no-group)
            active_mode="1. No group"
            ;;
        group)
            active_mode="2. Group"
            ;;
        group-cluster-no-score)
            active_mode="3. Group cluster no score"
            ;;
        group-cluster-score)
            active_mode="4. Group cluster score"
            ;;
        pairwise-reward)
            active_mode="5. Pairwise reward cluster"
            ;;
        *)
            active_mode="Unknown (${CRITIC_MODE})"
            ;;
    esac

    echo "Critic Modes (5 options) - Configure in src/config/evolve_config.yaml:"
    echo "  1. No group: use_group_critic=false (score each SQL individually)"
    echo "  2. Group: use_group_critic=true, use_cluster_mode=false (batch scoring)"
    echo "  3. Group cluster no score: critic_clusters() (filter/eliminate clusters)"
    echo "  4. Group cluster score: score cluster representatives, propagate to cluster members"
    echo "  5. Pairwise reward cluster: reward model reranking over cluster representatives"
    echo ""
    echo "Runtime CRITIC_MODE: ${CRITIC_MODE:-group}"
    echo "Runtime CRITIC_PROMPT: ${CRITIC_PROMPT:-1_score}"
    echo "Runtime TTS2_CRITIC_MODEL: ${TTS2_CRITIC_MODEL:-<config:model.critic_path>}"
    echo "Runtime Critic Args: ${CRITIC_ARGS:-<none>}"
    echo "Active Mode: ${active_mode}"
    echo ""
    echo "YAML defaults (overridden by runtime args above when present):"
    if [ -f "$config_file" ]; then
        grep -E "^\s*(use_group_critic|group_critic_prompt|use_cluster_mode|tau|gamma|consistency_weight):" "$config_file" | \
            sed 's/^  /  /' || echo "  [Could not read critic config]"
        echo -n "  pairwise_reward.enabled: "
        grep -A 1 "^pairwise_reward:" "$config_file" | grep "enabled:" | awk '{print $2}' || echo "false"
    else
        echo "  [Config file not found: $config_file]"
    fi
}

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
    echo "Critic Args: ${CRITIC_ARGS:-<none>}"
    echo "Teacher Mode: ${TEACHER_MODE}"
    echo "Sample Limit: ${LIMIT} (0 = full dataset)"
    echo "K: ${K}"
    echo "Resume From Elicit: ${RESUME_FROM_ELICIT} (1 = load elicit checkpoint and continue from iteration 1)"
    echo "Eval Only: ${EVAL_ONLY} (1 = skip inference/model loading)"
    echo "BestOfK Rerank: ${BEST_OF_K_RERANK} (eval-only: rerank topk + distinct)"
    echo "Num Workers: ${NUM_WORKERS}"
    if [ -n "$LIMIT_PREFIX" ]; then
        echo "Output Prefix: ${LIMIT_PREFIX}"
    fi
    echo "------------------------------------------------------------------------"
    if [ "$VERSION_CANONICAL" = "co-evolve" ]; then
        print_critic_config
    elif [ "$VERSION_CANONICAL" = "self-evolve" ]; then
        echo "Self-Evolve Mode:"
        echo "  Prompt style: ${PROMPT_STYLE:-no_exec}"
        echo "  Cluster selection: ${USE_CLUSTER_MODE_SELF:-false}"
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
    echo "--limit $LIMIT"
}

# Get RESUME_FROM_ELICIT argument
get_resume_from_elicit_arg() {
    echo ""
}

get_resume_arg() {
    get_resume_from_elicit_arg
}

# Get EVAL_ONLY argument
get_eval_only_arg() {
    if [ "$EVAL_ONLY" = "1" ] 2>/dev/null; then
        echo "--eval-only"
    else
        echo ""
    fi
}

get_best_of_k_rerank_arg() {
    case "${BEST_OF_K_RERANK:-1}" in
        1|true|True|TRUE|yes|Yes|YES|on|On|ON)
            echo "--best-of-k-rerank"
            ;;
        *)
            echo ""
            ;;
    esac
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

get_m_log_tag() {
    local m_list="${EXP_M_LIST:-${M:-1}}"
    m_list="${m_list//,/ }"
    # shellcheck disable=SC2206
    local values=($m_list)
    if [ "${#values[@]}" -eq 0 ]; then
        values=("1")
    fi
    local tag="M${values[0]}"
    local i
    for ((i=1; i<${#values[@]}; i++)); do
        tag="${tag}_${values[$i]}"
    done
    echo "$tag"
}

M_LOG_TAG=$(get_m_log_tag)
export LIMIT_PREFIX M_LOG_TAG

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
