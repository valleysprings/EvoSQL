#!/bin/bash
# RL training (GRPO) for SQL Critic - Qwen2.5-Coder-3B (8 GPUs)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../../.."

MODEL_TAG="qwen2.5-coder-3b"
DATA_INPUT="data/critic-data/full/v3/synsql/origin/${MODEL_TAG}/critic_training.jsonl"
DATA_OUTPUT="data/critic-train/${MODEL_TAG}"
CONFIG="src/multi_turn/config/training/rl/critic_grpo_${MODEL_TAG}.yaml"
LOG_DIR="logs/critic-training/rl"
LOG_FILE="${LOG_DIR}/${MODEL_TAG}.log"

cd "$PROJECT_ROOT"
mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "SQL Critic RL (GRPO) - ${MODEL_TAG}"
echo "Config: ${CONFIG}"
echo "Log: ${LOG_FILE}"
echo "========================================================================"

if [ ! -f "$DATA_INPUT" ]; then
    echo "Error: Training data not found: $DATA_INPUT"
    exit 1
fi

if [ ! -f "$CONFIG" ]; then
    echo "Error: Config not found: $CONFIG"
    exit 1
fi

{
    echo "========================================================================"
    echo "SQL Critic RL (GRPO) - ${MODEL_TAG}"
    echo "Start: $(date)"
    echo "Config: ${CONFIG}"
    echo "========================================================================"

    [ ! -f "${DATA_OUTPUT}/rl/train.jsonl" ] && \
        python src/sql-repair/detector/format_training_data.py \
            --input "$DATA_INPUT" --output "$DATA_OUTPUT" --format rl

    if python -c "import verl" 2>/dev/null; then
        CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m verl.trainer.main \
            --config "$CONFIG"
    else
        echo "veRL not installed. Config: $CONFIG"
    fi

    echo "========================================================================"
    echo "Done!"
    echo "End: $(date)"
    echo "========================================================================"
} 2>&1 | tee "$LOG_FILE"
