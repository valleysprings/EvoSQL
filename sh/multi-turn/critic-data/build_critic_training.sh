#!/bin/bash
# Build Critic Training Data from Debug Logs
# This script generates training data for a SQL critic model
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

# Default parameters
DEBUG_DIR="${DEBUG_DIR:-logs/debug/limit200/v3/bird/origin}"
OUTPUT_DIR="${OUTPUT_DIR:-data/critic_training}"
MODELS="${MODELS:-}"  # Empty = all models

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Generate output filename based on debug dir
# Extract: version/dataset/method from path
OUTPUT_NAME=$(echo "$DEBUG_DIR" | sed 's/logs\/debug\///' | tr '/' '_')
OUTPUT_FILE="${OUTPUT_DIR}/${OUTPUT_NAME}_critic.jsonl"

echo "========================================================================"
echo "Building Critic Training Data"
echo "========================================================================"
echo "Debug Dir: $DEBUG_DIR"
echo "Output: $OUTPUT_FILE"
echo "Models: ${MODELS:-all}"
echo "========================================================================"

cd "$PROJECT_ROOT"

# Run the build script
python src/sql-repair/detector/build_critic_data.py \
    --debug-dir "$DEBUG_DIR" \
    --output "$OUTPUT_FILE" \
    ${MODELS:+--models "$MODELS"} \
    --deduplicate \
    --analyze-errors

echo ""
echo "✓ Done! Output: $OUTPUT_FILE"
