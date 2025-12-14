#!/bin/bash
# Train SQL Critic with SFT using TRL (STaR approach)
#
# STaR (Self-Taught Reasoner) approach:
# 1. Generate reasoning for why SQL is wrong
# 2. Train model to predict scores + target + reasoning
# 3. Model learns to self-explain its judgments
#
# Usage:
#   bash sh/multi-turn/train-critic/train_sft.sh qwen3-4b
#   bash sh/multi-turn/train-critic/train_sft.sh qwen3-30b
set -e

MODEL_TAG="${1:-qwen3-4b}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

# Model paths
case "$MODEL_TAG" in
    qwen3-4b)
        MODEL_PATH="models/qwen3-4b"
        BATCH_SIZE=4
        GRAD_ACCUM=8
        ;;
    qwen3-30b)
        MODEL_PATH="models/qwen3-30b"
        BATCH_SIZE=4
        GRAD_ACCUM=8
        ;;
    *)
        echo "Unknown model: $MODEL_TAG"
        echo "Usage: $0 [qwen3-4b|qwen3-30b]"
        exit 1
        ;;
esac

# Paths
DATA_INPUT="data/critic-data/full/v3/synsql/origin/${MODEL_TAG}/critic_training.jsonl"
DATA_OUTPUT="data/critic-train/${MODEL_TAG}"
OUTPUT_MODEL="models/critic/${MODEL_TAG}"

echo "========================================================================"
echo "SQL Critic SFT Training (STaR with TRL)"
echo "========================================================================"
echo "Model: ${MODEL_TAG} (${MODEL_PATH})"
echo "Input data: ${DATA_INPUT}"
echo "Output: ${OUTPUT_MODEL}"
echo "Batch size: ${BATCH_SIZE}, Grad accum: ${GRAD_ACCUM}"
echo "========================================================================"

cd "$PROJECT_ROOT"

# Step 1: Prepare training data
echo ""
echo "=== Step 1: Preparing training data ==="
python src/sql-repair/detector/prepare_training_data.py \
    --input "$DATA_INPUT" \
    --output "$DATA_OUTPUT" \
    --format sft

# Step 2: Run training with TRL
echo ""
echo "=== Step 2: Running SFT training with TRL ==="

python src/sql-repair/detector/train_sft_trl.py \
    --data "${DATA_OUTPUT}/sft/train.json" \
    --val-data "${DATA_OUTPUT}/sft/val.json" \
    --model "$MODEL_PATH" \
    --output "$OUTPUT_MODEL" \
    --epochs 3 \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --lr 2e-5 \
    --max-length 2048 \
    --lora-r 64 \
    --lora-alpha 128

echo ""
echo "========================================================================"
echo "Training completed!"
echo "LoRA adapter saved to: ${OUTPUT_MODEL}"
echo ""
echo "Next step - merge adapter into base model:"
echo "  bash sh/multi-turn/train-critic/merge_lora.sh ${MODEL_TAG}"
echo "========================================================================"
