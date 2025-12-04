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
# Optimized Spider Evaluation - Template
# ============================================================================
# Uses all_metrics mode to compute all metrics in one efficient run:
#   - Greedy Search
#   - Major Voting (k=4, 8, 16)
#   - Pass@k (k=1, 4, 8, 16)
#
# Performance: 32 CPUs, 30s timeout, ~15-30 min for full evaluation
# ============================================================================

# ============================================================================
# CONFIGURATION - Update these variables for your model
# ============================================================================
MODEL_NAME="MODEL_NAME_PLACEHOLDER"  # e.g., "qwen3_4b"
ALGO="ALGO_PLACEHOLDER"              # e.g., "dapo", "grpo", "drgrpo"
STEP="STEP_PLACEHOLDER"              # e.g., "step15", "step30"
MODE="MODE_PLACEHOLDER"              # e.g., "dev" or "test"

# ============================================================================
# File paths - Automatically constructed from configuration
# ============================================================================
if [ "$MODE" = "dev" ]; then
    PRED_SQL_PATH="results/spider${MODE}-dp-${MODEL_NAME}_${ALGO}_${STEP}-generated_sql.json"
    GOLD_SQL_PATH="data/Spider/dev_gold.sql"
    DB_ROOT_PATH="data/Spider/database"
    TABLE_PATH="data/Spider/tables.json"
elif [ "$MODE" = "test" ]; then
    PRED_SQL_PATH="results/spider${MODE}-dp-${MODEL_NAME}_${ALGO}_${STEP}-generated_sql.json"
    GOLD_SQL_PATH="data/Spider/test_gold.sql"
    DB_ROOT_PATH="data/Spider/test_database"
    TABLE_PATH="data/Spider/test_tables.json"
else
    echo "ERROR: MODE must be 'dev' or 'test'"
    exit 1
fi

LOG_DIR="eval_res/spider/${ALGO}/${STEP}"
SAVE_DIR="sh/eval/spider"

mkdir -p $LOG_DIR

echo "================================================================================"
echo "Spider Evaluation (OPTIMIZED) - ${MODEL_NAME} ${ALGO} ${STEP} (${MODE})"
echo "================================================================================"
echo "Predictions: $PRED_SQL_PATH"
echo "Computing all metrics in one run..."
echo "  ✓ Greedy Search"
echo "  ✓ Major Voting (k=4, 8, 16)"
echo "  ✓ Pass@k (k=1, 4, 8, 16)"
echo ""
echo "Performance: 32 CPUs, 30s timeout"
echo "================================================================================"

if [ ! -f "$PRED_SQL_PATH" ]; then
    echo "ERROR: Prediction file not found: $PRED_SQL_PATH"
    exit 1
fi

nohup python src/eval/evaluation_spider_post.py \
    --pred $PRED_SQL_PATH \
    --gold $GOLD_SQL_PATH \
    --db_path $DB_ROOT_PATH \
    --table $TABLE_PATH \
    --save_dir $SAVE_DIR \
    --mode all_metrics \
    --sampling_num 16 \
    ${LIMIT:+--limit $LIMIT} \
    >> $LOG_DIR/${MODE}_spider-${MODEL_NAME}-all_metrics.log 2>&1 < /dev/null &

EVAL_PID=$!

echo ""
echo "✓ Evaluation started in background (PID: $EVAL_PID)"
echo "  Log:     $LOG_DIR/${MODE}_spider-${MODEL_NAME}-all_metrics.log"
echo "  Summary: ${PRED_SQL_PATH%.json}_all_metrics_summary.txt"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_DIR/${MODE}_spider-${MODEL_NAME}-all_metrics.log"
echo ""
echo "Check if running:"
echo "  ps -p $EVAL_PID"
echo ""
