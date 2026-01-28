#!/bin/bash
# Bird GRPO: Lineage-based evolution - 运行 bird 4 个 grpo 模型 on GPU 0-3
# Usage: LIMIT=10 bash grpo.sh

set -e

VERSION=lineage
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-10}
RESUME=${RESUME:-0}
export VERSION LIMIT RESUME
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../../.."
BIRD_DIR="${BASE_DIR}/standard/bird"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/bird/grpo"

mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Bird GRPO: Lineage - Running 4 grpo models on GPU 0-3"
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

echo "Starting Bird grpo lineage experiments (4 models on GPU 0-3)..."

# Define model configurations: "model_path|model_tag"
MODELS=(
    "checkpoints/qwen2.5-coder-3b-grpo|qwen2.5-3b"
    "checkpoints/qwen3-4b-thinking-grpo|qwen3-4b"
    "checkpoints/qwen2.5-coder-7b-grpo|qwen2.5-7b"
    "checkpoints/qwen3-30b-thinking-grpo|qwen3-30b"
)

# Run each model on a separate GPU
for i in "${!MODELS[@]}"; do
    IFS='|' read -r model_path model_tag <<< "${MODELS[$i]}"
    run_on_gpu $i "${BIRD_DIR}/grpo.sh" "${LOG_DIR}/${model_tag}.log" "$model_path" "$model_tag"
done

echo ""
echo "Monitor: tail -f ${LOG_DIR}/*.log"
echo "Waiting for all experiments to complete..."
wait
echo "Bird GRPO lineage completed!"
