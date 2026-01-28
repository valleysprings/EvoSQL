#!/bin/bash
# Spider GRPO: 运行 spider-test 和 spider-dev 各 4 个 grpo 模型 on GPU 0-7
# Usage: bash run.sh [iteration|lineage]

set -e

VERSION=${1:-${VERSION:-lineage}}
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-200}
RESUME=${RESUME:-0}
export VERSION LIMIT RESUME
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../.."
SPIDER_TEST_DIR="${BASE_DIR}/standard/spider-test"
SPIDER_DEV_DIR="${BASE_DIR}/standard/spider-dev"
LOG_DIR_TEST="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/spider-test/grpo"
LOG_DIR_DEV="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/spider-dev/grpo"

mkdir -p "$LOG_DIR_TEST" "$LOG_DIR_DEV"

echo "========================================================================"
echo "Spider GRPO: Running 8 grpo models on GPU 0-7"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Delay: ${DELAY}s"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpu=$1; local script=$2; local log=$3
    shift 3  # Remove first 3 arguments, remaining are script arguments
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME bash "$script" "$@" ) > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME bash "$script" "$@" > "$log" 2>&1 &
        echo "  GPU $gpu: $(basename $script) (PID: $!)"
    fi
}

# Define model configurations: "model_path|model_tag"
MODELS=(
    "checkpoints/qwen2.5-coder-3b-grpo|qwen2.5-3b"
    "checkpoints/qwen3-4b-thinking-grpo|qwen3-4b"
    "checkpoints/qwen2.5-coder-7b-grpo|qwen2.5-7b"
    "checkpoints/qwen3-30b-thinking-grpo|qwen3-30b"
)

echo "Starting Spider-Test grpo experiments (GPU 0-3)..."
for i in "${!MODELS[@]}"; do
    IFS='|' read -r model_path model_tag <<< "${MODELS[$i]}"
    run_on_gpu $i "${SPIDER_TEST_DIR}/grpo.sh" "${LOG_DIR_TEST}/${model_tag}.log" "$model_path" "$model_tag"
done

echo "Starting Spider-Dev grpo experiments (GPU 4-7)..."
for i in "${!MODELS[@]}"; do
    IFS='|' read -r model_path model_tag <<< "${MODELS[$i]}"
    gpu=$((i + 4))
    run_on_gpu $gpu "${SPIDER_DEV_DIR}/grpo.sh" "${LOG_DIR_DEV}/${model_tag}.log" "$model_path" "$model_tag"
done

echo ""
echo "Monitor: tail -f ${LOG_DIR_TEST}/*.log ${LOG_DIR_DEV}/*.log"
echo "Waiting for all experiments to complete..."
wait
echo "Spider GRPO completed!"
