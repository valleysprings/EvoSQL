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
# Optimized Spider Evaluation - gptoss20b origin
# ============================================================================
# Uses all_metrics mode to compute all metrics in one efficient run:
#   - Greedy Search
#   - Major Voting (k=4, 8, 16)
#   - Pass@k (k=1, 4, 8, 16)
#
# Performance: 32 CPUs, 30s timeout
# ============================================================================

echo "================================================================================"
echo "Spider Evaluation (OPTIMIZED) - gptoss20b origin"
echo "================================================================================"
echo "Computing all metrics in one run..."
echo "  ✓ Greedy Search"
echo "  ✓ Major Voting (k=4, 8, 16)"
echo "  ✓ Pass@k (k=1, 4, 8, 16)"
echo ""
echo "Performance: 32 CPUs, 30s timeout"
echo "================================================================================"

MODES=("dev" "test")

# Optional limit for quick testing
LIMIT=${LIMIT:-}

for MODE in "${MODES[@]}"; do

    if [ "$MODE" = "dev" ]; then
        DB=data/Spider/database
        PRED_SQL=eval_tmp/eval_details/one-pass/gptoss20b/origin/spider-dev/generated_sql.json
        GOLD_SQL=data/Spider/dev_gold.sql
        TABLE=data/Spider/tables.json
    elif [ "$MODE" = "test" ]; then
        DB=data/Spider/test_database
        PRED_SQL=eval_tmp/eval_details/one-pass/gptoss20b/origin/spider-test/generated_sql.json
        GOLD_SQL=data/Spider/test_gold.sql
        TABLE=data/Spider/test_tables.json
    else
        echo "Only support dev or test mode for Spider"
        exit 1
    fi

    SAVE_DIR=$(dirname $PRED_SQL)
    LOG_DIR="logs/eval/onepass/spider/origin/gptoss20b

    mkdir -p $LOG_DIR

    if [ ! -f "$PRED_SQL" ]; then
        echo "WARNING: Prediction file not found: $PRED_SQL"
        echo "Skipping $MODE dataset..."
        continue
    fi

    echo ""
    echo "Processing $MODE dataset..."

    nohup python src/eval/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode all_metrics \
        --save_pred_sqls False \
        --sampling_num 16 \
        ${LIMIT:+--limit $LIMIT} \
        --save_dir $SAVE_DIR >> $LOG_DIR/${MODE}_spider-gptoss20b-all_metrics.log 2>&1 < /dev/null &

    EVAL_PID=$!

    echo "✓ Evaluation started in background (PID: $EVAL_PID)"
    echo "  Log:     $LOG_DIR/${MODE}_spider-gptoss20b-all_metrics.log"
    echo "  Summary: ${PRED_SQL%.json}_all_metrics_summary.txt"
done

echo ""
echo "================================================================================"
echo "All evaluations started in background"
echo "================================================================================"
echo "Monitor progress with:"
echo "  tail -f eval_res/spider/origin/gptoss20b/dev_spider-gptoss20b-all_metrics.log"
echo ""
