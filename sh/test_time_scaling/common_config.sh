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
# VERSION: rsa / v2 / skeleton / v3
#
#   rsa      - Random Sample Aggregation (baseline, fast)
#              第一轮和后续轮用相同 prompt，随机采样
#
#   v2       - Execution-based Selection
#              区分 elicit/aggregation prompt，基于 SQL 执行结果选择
#
#   skeleton - Skeleton-based Mutation
#              提取 skeleton，随机目标 mutation，LLM confidence
#              问题：随机选择 base 和 target
#
#   v3       - Skeleton-Constrained with Verifier (RECOMMENDED)
#              分解式 elicit + 一致性路由 + 控制式 mutation + LLM verifier
#              推荐用于生产环境
#
# ============================================================
VERSION=${VERSION:-v3}

# ============================================================
# COMMON PARAMETERS
# ============================================================
LIMIT=${LIMIT:-100}        # 样本数限制 (0 = full dataset)
DELAY=${DELAY:-0}          # 延迟启动秒数

# Export for child processes
export VERSION LIMIT DELAY

# ============================================================
# VERSION-SPECIFIC ARGUMENTS
# ============================================================
get_method_args() {
    case $VERSION in
        rsa)
            echo "--method rsa"
            ;;
        v2)
            echo "--method v2"
            ;;
        skeleton)
            echo "--method skeleton --use-llm-confidence"
            ;;
        v3)
            # Default v3: force first round mutation, lower temp for round 0
            echo "--method v3 --consistency-threshold 0.6 --min-mutation-rounds 1 --first-round-temperature 0.6"
            ;;
        v3-no-force)
            # V3 without forced mutation (original behavior after bug fix)
            echo "--method v3 --consistency-threshold 0.6"
            ;;
        v3-fast)
            echo "--method v3 --no-verifier"
            ;;
        v3-full)
            echo "--method v3 --no-skip-consistent"
            ;;
        *)
            echo "Unknown VERSION: $VERSION" >&2
            echo "Valid options: rsa, v2, skeleton, v3, v3-no-force, v3-fast, v3-full" >&2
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

# ============================================================
# PRINT LOADED MESSAGE
# ============================================================
if [ -n "$VERBOSE" ]; then
    echo "[common_config] VERSION=${VERSION}, LIMIT=${LIMIT}, METHOD_ARGS=${METHOD_ARGS}"
fi
