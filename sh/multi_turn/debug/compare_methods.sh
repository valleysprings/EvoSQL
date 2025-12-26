#!/bin/bash
# Cross-model Analysis for BIRD dataset
# Compare false positives across training methods (origin, dapo, drgrpo, grpo)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

# Configuration
VERSION="${VERSION:-lineage}"
DATASET="${DATASET:-bird}"
SPLIT="${SPLIT:-dev}"  # dev or test
MODELS="${MODELS:-qwen3-4b qwen3-30b}"
METHODS="${METHODS:-origin dapo drgrpo grpo}"

# Paths
if [ "$SPLIT" = "test" ]; then
    BASE_DIR="eval_tmp/inference/full/${VERSION}"
else
    BASE_DIR="eval_tmp/inference/limit200/${VERSION}"
fi
OUTPUT_DIR="logs/analysis/${VERSION}/${DATASET}"

echo "========================================================================"
echo "Cross-Model Analysis"
echo "========================================================================"
echo "Version: $VERSION"
echo "Dataset: $DATASET ($SPLIT)"
echo "Models: $MODELS"
echo "Methods: $METHODS"
echo "Base dir: $BASE_DIR"
echo "========================================================================"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR"

# Run analysis
PYTHONPATH="$PWD/src/self-evolve:$PWD/src:$PYTHONPATH" python -m debug.analysis compare \
    --base-dir "$BASE_DIR" \
    --dataset "$DATASET" \
    --methods $METHODS \
    --output "${OUTPUT_DIR}/cross_compare_$(date +%Y%m%d_%H%M%S).json"

echo "Done! Results in $OUTPUT_DIR"
