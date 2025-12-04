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
# OPTIMIZED BIRD Evaluation Script Template
# ============================================================================
# This script uses the new "all_metrics" mode to efficiently compute all
# evaluation metrics in a single run:
#   - Greedy Search
#   - Major Voting (k=4, 8, 16)
#   - Pass@k (k=1, 4, 8, 16)
#
# Performance improvements:
#   - Executes all 16 SQL candidates ONCE and reuses results
#   - Uses 32 CPU cores (vs 20 before)
#   - 60 second timeout (vs 10 before) for large databases
#   - ~6-8x faster than running each metric separately
# ============================================================================

# ============================================================================
# CONFIGURATION - Modify these variables for your model/checkpoint
# ============================================================================

MODEL_NAME="qwen3b"              # e.g., qwen3b, qwen7b, qwen3-4b, qwen3_30b
ALGO="grpo"                      # e.g., grpo, drgrpo, dapo
STEP="step15"                    # e.g., step15, step30

# Construct paths
PRED_SQL_PATH="eval_tmp/eval_details/one-pass/${MODEL_NAME}/${ALGO}_${STEP}/bird/generated_sql.json"
GROUND_TRUTH_JSON_PATH="data/BIRD/dev.json"
DB_ROOT_PATH="data/BIRD/database"
LOG_DIR="eval_res/onepass/bird/${ALGO}/${STEP}"

# ============================================================================
# DO NOT MODIFY BELOW THIS LINE
# ============================================================================

mkdir -p $LOG_DIR

echo "================================================================================"
echo "BIRD Evaluation (OPTIMIZED MODE)"
echo "================================================================================"
echo "Model:       $MODEL_NAME"
echo "Algorithm:   $ALGO"
echo "Checkpoint:  $STEP"
echo ""
echo "Predictions: $PRED_SQL_PATH"
echo "Gold:        $GROUND_TRUTH_JSON_PATH"
echo "Databases:   $DB_ROOT_PATH"
echo ""
echo "This will compute ALL metrics in one efficient run:"
echo "  ✓ Greedy Search"
echo "  ✓ Major Voting (k=4, 8, 16)"
echo "  ✓ Pass@k (k=1, 4, 8, 16)"
echo ""
echo "Performance settings:"
echo "  - 32 CPU cores"
echo "  - 60 second timeout per query"
echo "  - Executes 16 candidates once and reuses results"
echo "================================================================================"
echo ""

# Check if prediction file exists
if [ ! -f "$PRED_SQL_PATH" ]; then
    echo "ERROR: Prediction file not found: $PRED_SQL_PATH"
    exit 1
fi

# Run evaluation
echo "Starting evaluation..."
nohup python src/eval/evaluation_bird_post.py \
    --pred $PRED_SQL_PATH \
    --gold $GROUND_TRUTH_JSON_PATH \
    --db_path $DB_ROOT_PATH \
    --mode all_metrics \
    --sampling_num 16 \
    ${LIMIT:+--limit $LIMIT} \
    >> $LOG_DIR/bird-${MODEL_NAME}-all_metrics.log 2>&1 < /dev/null &

EVAL_PID=$!

echo ""
echo "================================================================================"
echo "✓ Evaluation started in background!"
echo "================================================================================"
echo "Process ID: $EVAL_PID"
echo ""
echo "Results will be saved to:"
echo "  - Log file:     $LOG_DIR/bird-${MODEL_NAME}-all_metrics.log"
echo "  - Summary file: ${PRED_SQL_PATH%.json}_all_metrics_summary.txt"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_DIR/bird-${MODEL_NAME}-all_metrics.log"
echo ""
echo "Check if running:"
echo "  ps -p $EVAL_PID"
echo ""
echo "View summary (when complete):"
echo "  cat ${PRED_SQL_PATH%.json}_all_metrics_summary.txt"
echo "================================================================================"
