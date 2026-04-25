#!/bin/bash
# ============================================================================
# Single-Turn: Spider Origin (8 models on GPU 0-7, for dev and test)
# ============================================================================
# Usage: LIMIT=200 bash spider.sh
# ============================================================================
set -e

LIMIT=${LIMIT:-0}
K=${K:-16}
EVAL_ONLY=${EVAL_ONLY:-0}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-4800}
export LIMIT K EVAL_ONLY DEBUG DELAY
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"
source sh/single_turn/common_config.sh

echo "========================================================================"
echo "Single-Turn: Spider Origin (8 models on GPU 0-7)"
echo "========================================================================"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "DEBUG: ${DEBUG}"
echo "DELAY: ${DELAY}s"
echo "========================================================================"

trap '' HUP

# Define model configurations: "model_tag"
MODELS=(
    "qwen3-4b"
    "qwen3b"
    "qwen7b"
    "qwen3-30b"
    "sql-r1-3b"
    "sql-r1-7b"
    "omni7b"
    "gptoss20b"
)

run_on_gpu() {
    local gpu=$1; local model=$2; local dataset=$3; local log=$4
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep "$DELAY" && CUDA_VISIBLE_DEVICES=$gpu LIMIT=$LIMIT EVAL_ONLY=${EVAL_ONLY:-0} DEBUG=$DEBUG bash -c "
            source sh/single_turn/common_config.sh
            run_single_turn $model $dataset origin
        " ) > "$log" 2>&1 &
        echo "  GPU $gpu: $model on $dataset (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu LIMIT=$LIMIT EVAL_ONLY=${EVAL_ONLY:-0} DEBUG=$DEBUG bash -c "
            source sh/single_turn/common_config.sh
            run_single_turn $model $dataset origin
        " > "$log" 2>&1 &
        echo "  GPU $gpu: $model on $dataset (PID: $!)"
    fi
}

# Run for each dataset
for DATASET in spider-test; do
# for DATASET in spider-dev spider-test; do

    echo ""
    echo "Starting ${DATASET} origin experiments (8 models on GPU 0-7)..."

    # Run each model on a separate GPU
    for i in "${!MODELS[@]}"; do
        model="${MODELS[$i]}"
        LOG_DIR="logs/single_turn/${LIMIT_PREFIX}${DATASET}/${model}"
        mkdir -p "$LOG_DIR"
        run_on_gpu $i "$model" "$DATASET" "${LOG_DIR}/shell.log"
    done

    echo ""
    echo "Monitor: tail -f logs/single_turn/${LIMIT_PREFIX}${DATASET}/*/shell.log"
    echo "Waiting for ${DATASET} experiments to complete..."
    wait
    echo "${DATASET} Origin completed!"
done

echo ""
echo "All Spider Origin experiments completed!"
