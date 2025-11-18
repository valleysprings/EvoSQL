#!/bin/bash

# Quick test script for SQL self-evolve
# Runs on 10 samples with minimal iterations for fast testing

MODEL="models/qwen3-4b"
DATASET="spider"
SPLIT="dev"
OUTPUT_DIR="results/self-evolve-sql-test"

echo "=========================================="
echo "Quick Test: SQL Self-Evolve"
echo "Model: $MODEL"
echo "Dataset: $DATASET ($SPLIT)"
echo "Samples: 10 (limited for quick testing)"
echo "=========================================="
echo ""

python src/self-evolve/run_sql_self_evolve.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --output "$OUTPUT_DIR" \
    --K 4 \
    --M 2 \
    --T 2 \
    --context-window 1 \
    --temperature 1.0 \
    --max-tokens 2048 \
    --tp-size 4 \
    --dtype "bfloat16" \
    --seed 1234 \
    --limit 10

echo ""
echo "=========================================="
echo "Quick Test Complete!"
echo "=========================================="
echo ""
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "View metrics:"
echo "  cat $OUTPUT_DIR/metrics.jsonl | python -m json.tool"
echo ""
echo "Check first iteration:"
echo "  python -c \"import pickle; data=pickle.load(open('$OUTPUT_DIR/checkpoints/iter_0.pkl','rb')); print(f'Loaded {len(data)} problems'); print('First problem:'); print(data[0]['question']); print('First candidate:'); print(data[0]['candidates'][0][:500])\""
