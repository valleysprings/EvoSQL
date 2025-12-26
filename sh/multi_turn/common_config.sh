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

# ============================================================
# VERSION SELECTOR - 在这里统一选择版本
# ============================================================
# VERSION: iteration / iteration-noexec / lineage (recommended: lineage)
#
#   iteration       - Iteration-based Evolution with execution info (former v2)
#                     基于执行结果选择候选，prompt 包含执行信息
#
#   iteration-noexec - Iteration-based Evolution without execution info (former v1)
#                      随机采样，prompt 不包含执行信息
#
#   lineage         - Lineage-based Evolution with LLM Critic (RECOMMENDED)
#                     分解式 elicit + 一致性路由 + 控制式 evolution + LLM verifier
#                     推荐用于生产环境
#
# ============================================================
VERSION=${VERSION:-lineage}

# ============================================================
# COMMON PARAMETERS
# ============================================================
LIMIT=${LIMIT:-100}        # 样本数限制 (0 = full dataset)
DELAY=${DELAY:-0}          # 延迟启动秒数
RESUME=${RESUME:-0}        # 断点续跑 (1 = resume from checkpoint)
DEBUG=${DEBUG:-0}          # 调试模式 (1 = enable debug)

# Disable tokenizers parallelism to avoid fork warnings with ProcessPoolExecutor
export TOKENIZERS_PARALLELISM=false

# Disable HuggingFace online checks (for custom architectures like gpt-oss)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Export for child processes
export VERSION LIMIT DELAY RESUME DEBUG

# ============================================================
# VERSION-SPECIFIC ARGUMENTS
# ============================================================
get_method_args() {
    case $VERSION in
        iteration)
            # Iteration with execution info (former v2)
            echo "--method iteration --prompt-style exec"
            ;;
        iteration-noexec)
            # Iteration without execution info (former v1)
            echo "--method iteration --prompt-style rsa"
            ;;
        lineage)
            # Lineage-based evolution with LLM critic (recommended)
            echo "--method lineage --first-round-temperature 0.6"
            ;;
        lineage-overgen)
            # Lineage with over-generation
            echo "--method lineage --first-round-temperature 0.6 --rollout-multiplier 4"
            ;;
        lineage-force)
            # 强制evolve：不跳过一致问题 + 即使LLM选NONE也evolve
            echo "--method lineage --first-round-temperature 0.6 --no-skip-consistent --force-evolve"
            ;;
        lineage-force-overgen)
            # 强制evolve + over-generation
            echo "--method lineage --first-round-temperature 0.6 --rollout-multiplier 4 --no-skip-consistent --force-evolve"
            ;;
        *)
            echo "Unknown VERSION: $VERSION" >&2
            echo "Valid options: iteration, iteration-noexec, lineage, lineage-overgen, lineage-force, lineage-force-overgen" >&2
            exit 1
            ;;
    esac
}

# Get method args
METHOD_ARGS=$(get_method_args)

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
    echo "Version: ${VERSION}"
    echo "Method Args: ${METHOD_ARGS}"
    echo "Sample Limit: ${LIMIT} (0 = full dataset)"
    echo "Resume: ${RESUME} (1 = resume from checkpoint)"
    if [ -n "$LIMIT_PREFIX" ]; then
        echo "Output Prefix: ${LIMIT_PREFIX}"
    fi
    echo "========================================================================"
}

# Get output directory with version prefix
get_output_dir() {
    local base_dir=$1
    echo "${base_dir}/${VERSION}"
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

# Get DEBUG argument
get_debug_arg() {
    if [ "$DEBUG" = "1" ] 2>/dev/null; then
        echo "--debug"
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
# PRINT LOADED MESSAGE
# ============================================================
if [ -n "$VERBOSE" ]; then
    echo "[common_config] VERSION=${VERSION}, LIMIT=${LIMIT}, METHOD_ARGS=${METHOD_ARGS}"
fi
