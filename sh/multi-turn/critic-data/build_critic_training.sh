#!/bin/bash
# Build Critic Training Data Pipeline
#
# Step 1: Extract all candidates from checkpoints
# Step 2: Build critic training data (filter high-conf-wrong)
#
# Usage:
#   # Full pipeline for qwen3-4b
#   bash sh/multi-turn/critic-data/build_critic_training.sh
#
#   # For qwen3-30b
#   MODEL=qwen3-30b NUM_SHARDS=8 bash sh/multi-turn/critic-data/build_critic_training.sh
#
#   # Skip extraction (if already done)
#   SKIP_EXTRACT=1 bash sh/multi-turn/critic-data/build_critic_training.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

# Configuration
MODEL="${MODEL:-qwen3-4b}"
DATASET="${DATASET:-synsql}"
VERSION="${VERSION:-v3}"
METHOD="${METHOD:-origin}"
PREFIX="${PREFIX:-full}"
NUM_SHARDS="${NUM_SHARDS:-16}"  # 16 for 4b, 8 for 30b

# Paths
CHECKPOINT_DIR="eval_tmp/inference/${PREFIX}/${VERSION}/${MODEL}/${METHOD}/${DATASET}"
OUTPUT_DIR="data/critic-data/${PREFIX}/${VERSION}/${DATASET}/${METHOD}/${MODEL}"
ALL_CANDIDATES="${OUTPUT_DIR}/all_candidates.jsonl"
CRITIC_TRAINING="${OUTPUT_DIR}/critic_training.jsonl"

echo "========================================================================"
echo "Critic Training Data Pipeline"
echo "========================================================================"
echo "Model: $MODEL"
echo "Dataset: $DATASET"
echo "Checkpoint dir: $CHECKPOINT_DIR"
echo "Output dir: $OUTPUT_DIR"
echo "Num shards: $NUM_SHARDS"
echo "========================================================================"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR"

# Step 1: Extract all candidates from checkpoints
if [ "${SKIP_EXTRACT:-0}" != "1" ]; then
    echo ""
    echo "=== Step 1: Extracting candidates from checkpoints ==="
    python src/utils/extraction/for_critic.py \
        --checkpoint-dir "$CHECKPOINT_DIR" \
        --output "$ALL_CANDIDATES" \
        --num-shards "$NUM_SHARDS" \
        --workers 8
else
    echo ""
    echo "=== Step 1: Skipped (SKIP_EXTRACT=1) ==="
fi

# Step 2: Build critic training data
echo ""
echo "=== Step 2: Building critic training data ==="
python src/sql-repair/detector/build_critic_data.py \
    --input "$ALL_CANDIDATES" \
    --output "$CRITIC_TRAINING" \
    --only-high-conf-wrong \
    --deduplicate \
    --no-analyze  # Skip clause analysis for speed, can enable if needed

echo ""
echo "========================================================================"
echo "Done!"
echo "  All candidates: $ALL_CANDIDATES"
echo "  Critic training: $CRITIC_TRAINING"
echo "========================================================================"
