#!/bin/bash
# Train SQL Detector/Critic Model
#
# Usage:
#   # Default training (LoRA)
#   bash sh/multi-turn/train-critic/train_detector.sh
#
#   # Full fine-tuning
#   NO_LORA=1 bash sh/multi-turn/train-critic/train_detector.sh
#
#   # Custom data/model
#   DATA=data/critic_training/custom.jsonl \
#   MODEL=Qwen/Qwen2.5-7B \
#   bash sh/multi-turn/train-critic/train_detector.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

cd "$PROJECT_ROOT"

# Default parameters
DATA="${DATA:-data/critic_training/synsql_all_critic.jsonl}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B}"
OUTPUT="${OUTPUT:-models/critic/synsql_critic}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-2e-5}"
MAX_LENGTH="${MAX_LENGTH:-2048}"

# LoRA settings
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
NO_LORA="${NO_LORA:-0}"

echo "========================================================================"
echo "Training SQL Detector/Critic Model"
echo "========================================================================"
echo "Data:       $DATA"
echo "Model:      $MODEL"
echo "Output:     $OUTPUT"
echo "Epochs:     $EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "LoRA:       $([ "$NO_LORA" = "1" ] && echo "Disabled" || echo "Enabled (r=$LORA_R, alpha=$LORA_ALPHA)")"
echo "========================================================================"

# Check data exists
if [ ! -f "$DATA" ]; then
    echo "Error: Training data not found: $DATA"
    echo "Please run the data generation pipeline first:"
    echo "  1. bash sh/multi-turn/critic-data/synsql/origin/qwen3-4b-parallel-1.sh"
    echo "  2. python src/debug/merge_shards.py <dir> <num_shards>"
    echo "  3. bash sh/multi-turn/critic-data/build_critic_training.sh"
    exit 1
fi

# Build command
CMD="python src/sql-repair/detector/train_critic.py \
    --data $DATA \
    --model $MODEL \
    --output $OUTPUT \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --grad-accum $GRAD_ACCUM \
    --lr $LR \
    --max-length $MAX_LENGTH \
    --lora-r $LORA_R \
    --lora-alpha $LORA_ALPHA"

if [ "$NO_LORA" = "1" ]; then
    CMD="$CMD --no-lora"
fi

echo ""
echo "Running: $CMD"
echo ""

eval $CMD

echo ""
echo "========================================================================"
echo "Training completed!"
echo "Model saved to: $OUTPUT"
echo "========================================================================"
