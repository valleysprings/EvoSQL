#!/bin/bash
# Merge LoRA adapter into base model
#
# Usage:
#   bash sh/multi_turn/critic-train/merge_lora.sh qwen3-4b
#   bash sh/multi_turn/critic-train/merge_lora.sh qwen3-4b checkpoint-432
#   bash sh/multi_turn/critic-train/merge_lora.sh qwen3-30b
set -e

MODEL_TAG="${1:-qwen3-4b}"
CHECKPOINT="${2:-}"  # Optional: specific checkpoint, e.g., checkpoint-432

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

# Model paths
case "$MODEL_TAG" in
    qwen3-4b)
        BASE_MODEL="models/qwen3-4b"
        ;;
    qwen3-30b)
        BASE_MODEL="models/qwen3-30b"
        ;;
    *)
        echo "Unknown model: $MODEL_TAG"
        echo "Usage: $0 [qwen3-4b|qwen3-30b] [checkpoint-name]"
        exit 1
        ;;
esac

# Adapter path
ADAPTER_DIR="models/critic/${MODEL_TAG}"
if [ -n "$CHECKPOINT" ]; then
    ADAPTER_PATH="${ADAPTER_DIR}/${CHECKPOINT}"
else
    # Use the main adapter directory (or find latest checkpoint)
    if [ -f "${ADAPTER_DIR}/adapter_config.json" ]; then
        ADAPTER_PATH="${ADAPTER_DIR}"
    else
        # Find latest checkpoint
        LATEST=$(ls -d ${ADAPTER_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)
        if [ -n "$LATEST" ]; then
            ADAPTER_PATH="$LATEST"
        else
            echo "Error: No adapter found in ${ADAPTER_DIR}"
            exit 1
        fi
    fi
fi

OUTPUT_PATH="models/critic/${MODEL_TAG}-merged"

echo "========================================================================"
echo "Merging LoRA Adapter"
echo "========================================================================"
echo "Base model: ${BASE_MODEL}"
echo "Adapter: ${ADAPTER_PATH}"
echo "Output: ${OUTPUT_PATH}"
echo "========================================================================"

cd "$PROJECT_ROOT"

python src/sql-repair/detector/merge_lora.py \
    --base "$BASE_MODEL" \
    --adapter "$ADAPTER_PATH" \
    --output "$OUTPUT_PATH" \
    --dtype bfloat16

echo ""
echo "========================================================================"
echo "Merge completed!"
echo "Merged model: ${OUTPUT_PATH}"
echo ""
echo "To use the merged model:"
echo "  --critic-model ${OUTPUT_PATH}"
echo "========================================================================"
