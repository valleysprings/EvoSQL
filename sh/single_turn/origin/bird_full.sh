#!/bin/bash
# ============================================================================
# Single-Turn: BIRD Origin (8 models on GPU 0-7)
# ============================================================================
# Usage: LIMIT=200 bash bird.sh
# ============================================================================
set -e

LIMIT=${LIMIT:-200}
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
echo "Single-Turn: BIRD Origin (8 models on GPU 0-7)"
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
    local gpu=$1; local model=$2; local log=$3
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep "$DELAY" && CUDA_VISIBLE_DEVICES=$gpu LIMIT=$LIMIT DEBUG=$DEBUG bash -c "
            source sh/single_turn/common_config.sh
            run_single_turn $model bird origin
        " ) > "$log" 2>&1 &
        echo "  GPU $gpu: $model (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu LIMIT=$LIMIT DEBUG=$DEBUG bash -c "
            source sh/single_turn/common_config.sh
            run_single_turn $model bird origin
        " > "$log" 2>&1 &
        echo "  GPU $gpu: $model (PID: $!)"
    fi
}

echo "Starting BIRD origin experiments (8 models on GPU 0-7)..."

# Run each model on a separate GPU
for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    LOG_DIR="logs/single_turn/${LIMIT_PREFIX}bird/${model}"
    mkdir -p "$LOG_DIR"
    run_on_gpu $i "$model" "${LOG_DIR}/shell.log"
done

echo ""
echo "Monitor: tail -f logs/single_turn/${LIMIT_PREFIX}bird/*/shell.log"
echo "Waiting for all experiments to complete..."
wait
echo "BIRD Origin completed!"
