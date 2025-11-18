#!/bin/bash

# Ablation study: Compare different context window settings
# This script runs self-evolve with different configurations

MODEL="Qwen/Qwen3-4B-Instruct-2507"
DATASET="lcb"
BASE_OUTPUT="results/self-evolve-ablation"

# Common parameters
K=8
M=4
T=5
TEMPERATURE=1.0
MAX_TOKENS=8192
TP_SIZE=4
DTYPE="bfloat16"

echo "=========================================="
echo "Self-Evolve Ablation Study"
echo "=========================================="
echo ""

# Experiment 1: Markovian (context_window=1)
echo "[1/4] Running Markovian (context_window=1)..."
python src/self-evolve/run_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --output "$BASE_OUTPUT/markovian" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window 1 \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed 1234

# Experiment 2: Two-step memory (context_window=2)
echo ""
echo "[2/4] Running Two-step memory (context_window=2)..."
python src/self-evolve/run_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --output "$BASE_OUTPUT/two_step" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window 2 \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed 1234

# Experiment 3: Three-step memory (context_window=3)
echo ""
echo "[3/4] Running Three-step memory (context_window=3)..."
python src/self-evolve/run_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --output "$BASE_OUTPUT/three_step" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window 3 \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed 1234

# Experiment 4: Full history (context_window=-1)
echo ""
echo "[4/4] Running Full history (context_window=-1)..."
python src/self-evolve/run_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --output "$BASE_OUTPUT/full_history" \
    --K "$K" \
    --M "$M" \
    --T "$T" \
    --context-window -1 \
    --temperature "$TEMPERATURE" \
    --max-tokens "$MAX_TOKENS" \
    --tp-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --seed 1234

echo ""
echo "=========================================="
echo "Ablation Study Complete!"
echo "Results saved to: $BASE_OUTPUT"
echo "=========================================="
echo ""
echo "To compare results:"
echo "  python src/self-evolve/analyze_results.py --input $BASE_OUTPUT"
