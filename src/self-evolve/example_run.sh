#!/bin/bash

# Example script to run SQL self-evolve
# Customize the parameters as needed

# Model (use local model paths)
# Available models in models/:
#   - models/qwen3-30b
#   - models/qwen3-4b
#   - models/SQL3B
#   - models/SQL7B
#   - models/OmniSQL7B
#   - models/Qwen2.5-Coder-3B-Instruct
#   - models/Qwen2.5-Coder-7B-Instruct

MODEL="models/qwen3-4b"
# MODEL="models/SQL7B"
# MODEL="models/qwen3-30b"

# Dataset
DATASET="spider"  # or "bird"
SPLIT="dev"

# Output directory
MODEL_NAME=$(basename $MODEL)
OUTPUT_DIR="results/self-evolve-sql/${MODEL_NAME}"

# Self-evolve hyperparameters
K=8          # Number of rollouts per iteration
M=4          # Number of samples for aggregation
T=5          # Number of iterations
CONTEXT_WINDOW=1  # 1=Markovian, >1=multi-step, -1=full history

# Generation parameters
TEMPERATURE=1.0
MAX_TOKENS=2048  # SQL queries are typically shorter

# Model parameters
TP_SIZE=4
DTYPE="bfloat16"
SEED=1234

# For quick testing, limit to 10 samples
# LIMIT=10

# Run command
python src/self-evolve/run_sql_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --output "$OUTPUT_DIR" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window "$CONTEXT_WINDOW" \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed "$SEED"
    # --limit "$LIMIT" \
    # --resume

echo ""
echo "Results saved to: $OUTPUT_DIR"
echo "View metrics: cat $OUTPUT_DIR/metrics.jsonl"
