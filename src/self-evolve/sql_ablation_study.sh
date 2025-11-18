#!/bin/bash

# Ablation study for SQL self-evolve
# Compare different context window settings

MODEL="models/qwen3-4b"
DATASET="spider"
SPLIT="dev"
BASE_OUTPUT="results/self-evolve-sql-ablation"

# Common parameters
K=8
M=4
T=5
TEMPERATURE=1.0
MAX_TOKENS=2048
TP_SIZE=4
DTYPE="bfloat16"
SEED=1234

# For quick testing (comment out for full run)
# LIMIT=50

echo "=========================================="
echo "SQL Self-Evolve Ablation Study"
echo "Model: $MODEL"
echo "Dataset: $DATASET ($SPLIT)"
echo "=========================================="
echo ""

# Experiment 1: Markovian (context_window=1)
echo "[1/4] Running Markovian (context_window=1)..."
python src/self-evolve/run_sql_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --output "$BASE_OUTPUT/markovian" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window 1 \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed "$SEED"
    # --limit "$LIMIT"

# Experiment 2: Two-step memory (context_window=2)
echo ""
echo "[2/4] Running Two-step memory (context_window=2)..."
python src/self-evolve/run_sql_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --output "$BASE_OUTPUT/two_step" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window 2 \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed "$SEED"
    # --limit "$LIMIT"

# Experiment 3: Three-step memory (context_window=3)
echo ""
echo "[3/4] Running Three-step memory (context_window=3)..."
python src/self-evolve/run_sql_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --output "$BASE_OUTPUT/three_step" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window 3 \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed "$SEED"
    # --limit "$LIMIT"

# Experiment 4: Full history (context_window=-1)
echo ""
echo "[4/4] Running Full history (context_window=-1)..."
python src/self-evolve/run_sql_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --output "$BASE_OUTPUT/full_history" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window -1 \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed "$SEED"
    # --limit "$LIMIT"

echo ""
echo "=========================================="
echo "Ablation Study Complete!"
echo "Results saved to: $BASE_OUTPUT"
echo "=========================================="
echo ""
echo "To compare results:"
echo "  python src/self-evolve/analyze_results.py --input $BASE_OUTPUT"
