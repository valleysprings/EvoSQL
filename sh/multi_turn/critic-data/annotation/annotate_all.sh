#!/bin/bash
# Annotate all models' critic data with external LLM
#
# Usage:
#   # Set API key first
#   export OPENAI_API_KEY="your-api-key"
#
#   # Run annotation for all models
#   bash sh/multi_turn/critic-data/annotation/annotate_all.sh
#
#   # Or run for specific model
#   MODEL=qwen3-4b bash sh/multi_turn/critic-data/annotation/annotate_all.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../../.."

# Configuration
VERSION="${VERSION:-lineage}"
DATASET="${DATASET:-synsql}"
METHOD="${METHOD:-origin}"
PREFIX="${PREFIX:-full}"

# LLM config
MODEL_LLM="${MODEL_LLM:-gemini-2.5-flash}"
BASE_URL="${BASE_URL:-https://new.gptgod.cloud/v1}"
WORKERS="${WORKERS:-4}"

# Models to annotate
if [ -n "$MODEL" ]; then
    MODELS=("$MODEL")
else
    MODELS=(
        "qwen2.5-coder-3b"
        "qwen2.5-coder-7b"
        "qwen3-4b"
        "qwen3-30b"
    )
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:$PYTHONPATH"

echo "========================================================================"
echo "External LLM Annotation for Critic Data"
echo "========================================================================"
echo "LLM Model: ${MODEL_LLM}"
echo "Base URL: ${BASE_URL}"
echo "Workers: ${WORKERS}"
echo "Models to annotate: ${MODELS[*]}"
echo "========================================================================"

for model in "${MODELS[@]}"; do
    INPUT_DIR="data/critic-data/${PREFIX}/${VERSION}/${DATASET}/${METHOD}/${model}"

    # Input: critic_training.jsonl (filtered high-conf-wrong samples from raw)
    INPUT_FILE="${INPUT_DIR}/critic_training.jsonl"
    # Output: annotated.jsonl (new file with external LLM annotations)
    OUTPUT_FILE="${INPUT_DIR}/annotated.jsonl"

    if [ ! -f "$INPUT_FILE" ]; then
        echo "Skipping ${model}: input file not found: ${INPUT_FILE}"
        continue
    fi

    echo ""
    echo "========================================================================"
    echo "Annotating: ${model}"
    echo "========================================================================"
    echo "Input: ${INPUT_FILE}"
    echo "Output: ${OUTPUT_FILE}"

    python src/multi_turn/trainer/detector/data_gen/external_annotate.py \
        --input "$INPUT_FILE" \
        --output "$OUTPUT_FILE" \
        --provider openai \
        --model "$MODEL_LLM" \
        --base-url "$BASE_URL" \
        --workers "$WORKERS" \
        --skip-correct

    echo "Done: ${model}"
done

echo ""
echo "========================================================================"
echo "All annotations complete!"
echo "========================================================================"
