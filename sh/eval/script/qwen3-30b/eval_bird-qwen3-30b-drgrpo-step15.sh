#!/bin/bash
# ============================================================================
# Ensure running from project root
# ============================================================================
if [ ! -f "src/eval/evaluation_spider_post.py" ] && [ ! -f "src/eval/evaluation_bird_post.py" ]; then
    echo "ERROR: Please run this script from the project root directory"
    echo "Usage: bash sh/eval/script/.../script_name.sh"
    exit 1
fi

# ============================================================================
# Optimized BIRD Evaluation - qwen3_30b drgrpo step15
# ============================================================================
# Uses all_metrics mode to compute all metrics in one efficient run:
#   - Greedy Search
#   - Major Voting (k=4, 8, 16)
#   - Pass@k (k=1, 4, 8, 16)
#
# Performance: 32 CPUs, 60s timeout, ~30-45 min for full evaluation
# ============================================================================

MODEL_NAME="qwen3_30b"
ALGO="drgrpo"
STEP="step15"

# Optional limit for quick testing
LIMIT=${LIMIT:-}

PRED_SQL_PATH="eval_tmp/eval_details/one-pass/${MODEL_NAME}/${ALGO}_${STEP}/bird/generated_sql.json"
GROUND_TRUTH_JSON_PATH="data/BIRD/dev.json"
DB_ROOT_PATH="data/BIRD/database"
LOG_DIR="logs/eval/onepass/bird/${ALGO}/${STEP}"

mkdir -p $LOG_DIR

echo "================================================================================"
echo "BIRD Evaluation (OPTIMIZED) - qwen3_30b $ALGO $STEP"
echo "================================================================================"
echo "Predictions: $PRED_SQL_PATH"
echo "Computing all metrics in one run..."
echo "  ✓ Greedy Search"
echo "  ✓ Major Voting (k=4, 8, 16)"
echo "  ✓ Pass@k (k=1, 4, 8, 16)"
echo ""
echo "Performance: 32 CPUs, 60s timeout"
echo "================================================================================"

if [ ! -f "$PRED_SQL_PATH" ]; then
    echo "ERROR: Prediction file not found: $PRED_SQL_PATH"
    exit 1
fi

nohup python src/eval/evaluation_bird_post.py \
    --pred $PRED_SQL_PATH \
    --gold $GROUND_TRUTH_JSON_PATH \
    --db_path $DB_ROOT_PATH \
    --save_dir eval_tmp/eval_details/one-pass/${MODEL_NAME}/${ALGO}_${STEP}/bird \
    --mode all_metrics \
    --sampling_num 16 \
    ${LIMIT:+--limit $LIMIT} \
    >> $LOG_DIR/bird-${MODEL_NAME}-all_metrics.log 2>&1 < /dev/null &

EVAL_PID=$!

echo ""
echo "✓ Evaluation started in background (PID: $EVAL_PID)"
echo "  Log:     $LOG_DIR/bird-${MODEL_NAME}-all_metrics.log"
echo "  Summary: ${PRED_SQL_PATH%.json}_all_metrics_summary.txt"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_DIR/bird-${MODEL_NAME}-all_metrics.log"
echo ""
echo "Check if running:"
echo "  ps -p $EVAL_PID"
