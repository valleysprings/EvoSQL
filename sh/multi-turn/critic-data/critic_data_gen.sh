#!/bin/bash
# Critic Training Data Preparation
#
# Prepares raw training data for SQL Critic:
# 1. Extract candidates from checkpoints
# 2. Build critic data (filter high-conf-wrong)
#
# After this, run STaR training which handles:
# - Rationalization generation
# - Rejection sampling
# - Training loop
#
# Usage:
#   MODEL=qwen3-30b bash sh/multi-turn/critic-data/critic_data_gen.sh
#   MODEL=qwen3-4b bash sh/multi-turn/critic-data/critic_data_gen.sh
#
#   # Skip extraction (if checkpoints already processed)
#   SKIP_EXTRACT=1 MODEL=qwen3-30b bash sh/multi-turn/critic-data/critic_data_gen.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

# =============================================================================
# Configuration
# =============================================================================
MODEL="${MODEL:-qwen3-30b}"
DATASET="${DATASET:-synsql}"
VERSION="${VERSION:-v3}"
METHOD="${METHOD:-origin}"
PREFIX="${PREFIX:-full}"

# Model-specific defaults
case "$MODEL" in
    qwen3-30b)
        NUM_SHARDS="${NUM_SHARDS:-8}"
        ;;
    qwen3-4b)
        NUM_SHARDS="${NUM_SHARDS:-16}"
        ;;
    *)
        NUM_SHARDS="${NUM_SHARDS:-8}"
        ;;
esac

# =============================================================================
# Paths
# =============================================================================
CHECKPOINT_DIR="eval_tmp/inference/${PREFIX}/${VERSION}/${MODEL}/${METHOD}/${DATASET}"
OUTPUT_DIR="data/critic-data/${PREFIX}/${VERSION}/${DATASET}/${METHOD}/${MODEL}"
ALL_CANDIDATES="${OUTPUT_DIR}/all_candidates.jsonl"
CRITIC_TRAINING="${OUTPUT_DIR}/critic_training.jsonl"

LOG_DIR="logs/critic-data/${MODEL}/critic"
LOG_FILE="${LOG_DIR}/data_gen_$(date +%Y%m%d_%H%M%S).log"

# =============================================================================
# Print Configuration
# =============================================================================
echo "========================================================================"
echo "Critic Training Data Preparation"
echo "========================================================================"
echo "Model:        $MODEL"
echo "Dataset:      $DATASET"
echo "Num shards:   $NUM_SHARDS"
echo "Checkpoint:   $CHECKPOINT_DIR"
echo "Output:       $OUTPUT_DIR"
echo "========================================================================"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# Set PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/src/self-evolve:$PYTHONPATH"

{
    echo "========================================================================"
    echo "Critic Data Preparation - ${MODEL}"
    echo "Start: $(date)"
    echo "========================================================================"

    # =========================================================================
    # Step 1: Extract candidates from checkpoints
    # =========================================================================
    if [ "${SKIP_EXTRACT:-0}" != "1" ]; then
        echo ""
        echo "=== Step 1: Extracting candidates from checkpoints ==="

        if [ ! -d "$CHECKPOINT_DIR" ]; then
            echo "ERROR: Checkpoint directory not found: $CHECKPOINT_DIR"
            echo ""
            echo "Run inference first:"
            echo "  bash sh/multi-turn/critic-data/synsql-debug/${MODEL}-parallel-1.sh"
            exit 1
        fi

        python src/utils/extraction/for_critic.py \
            --checkpoint-dir "$CHECKPOINT_DIR" \
            --output "$ALL_CANDIDATES" \
            --num-shards "$NUM_SHARDS" \
            --workers 8

        echo "  Output: $ALL_CANDIDATES"
        echo "  Count: $(wc -l < "$ALL_CANDIDATES") entries"
    else
        echo ""
        echo "=== Step 1: Skipped (SKIP_EXTRACT=1) ==="
        if [ -f "$ALL_CANDIDATES" ]; then
            echo "  Using existing: $ALL_CANDIDATES ($(wc -l < "$ALL_CANDIDATES") entries)"
        else
            echo "  WARNING: $ALL_CANDIDATES not found!"
        fi
    fi

    # =========================================================================
    # Step 2: Build critic training data (filter high-conf-wrong)
    # =========================================================================
    if [ "${SKIP_BUILD:-0}" != "1" ]; then
        echo ""
        echo "=== Step 2: Building critic training data ==="

        if [ ! -f "$ALL_CANDIDATES" ]; then
            echo "ERROR: All candidates not found: $ALL_CANDIDATES"
            exit 1
        fi

        python src/sql-repair/detector/build_critic_data.py \
            --input "$ALL_CANDIDATES" \
            --output "$CRITIC_TRAINING" \
            --only-high-conf-wrong \
            --deduplicate \
            --no-analyze

        echo "  Output: $CRITIC_TRAINING"
        echo "  Count: $(wc -l < "$CRITIC_TRAINING") entries"
    else
        echo ""
        echo "=== Step 2: Skipped (SKIP_BUILD=1) ==="
        if [ -f "$CRITIC_TRAINING" ]; then
            echo "  Using existing: $CRITIC_TRAINING ($(wc -l < "$CRITIC_TRAINING") entries)"
        else
            echo "  WARNING: $CRITIC_TRAINING not found!"
        fi
    fi

    # =========================================================================
    # Summary
    # =========================================================================
    echo ""
    echo "========================================================================"
    echo "Data Preparation Complete!"
    echo "========================================================================"
    echo ""
    echo "Generated files:"
    echo "  All candidates:  $ALL_CANDIDATES"
    echo "  Critic training: $CRITIC_TRAINING"
    echo ""
    echo "Next step - STaR training (includes rationalization + rejection + training):"
    echo "  bash sh/multi-turn/critic-train/star/${MODEL}.sh"
    echo "========================================================================"
    echo "End: $(date)"
    echo "========================================================================"

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "Log saved to: $LOG_FILE"
