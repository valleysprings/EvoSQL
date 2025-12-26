#!/bin/bash
# STaR Training for SQL Critic - Qwen2.5-Coder-3B
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../../.."

MODEL="models/Qwen2.5-Coder-3B-Instruct"
DATA="data/critic-data/full/v3/synsql/origin/qwen2.5-coder-3b/critic_training.jsonl"
OUTPUT="models/critic/qwen2.5-3b-star"

NUM_ROUNDS="${NUM_ROUNDS:-3}"
LOG_DIR="logs/critic-training/star"
LOG_FILE="${LOG_DIR}/qwen2.5-3b_$(date +%Y%m%d_%H%M%S).log"

cd "$PROJECT_ROOT"
mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "STaR Training - Qwen2.5-Coder-3B"
echo "Log: ${LOG_FILE}"
echo "========================================================================"

{
    # 3B model: TP=1 for generation, 8 GPUs for training
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    python src/multi_turn/trainer/detector/training/train_star.py \
        --model "$MODEL" \
        --data "$DATA" \
        --output "$OUTPUT" \
        --num-rounds "$NUM_ROUNDS" \
        --tensor-parallel 1 \
        --gen-batch-size 64 \
        --train-batch-size 4 \
        --grad-accum 4 \
        --epochs 1 \
        --lora-rank 64

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "Log saved to: $LOG_FILE"
