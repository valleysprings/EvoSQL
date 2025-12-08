#!/bin/bash
# ============================================================================
# Combined Inference + Evaluation Script
# ============================================================================
# Model: qwen7b-drgrpo_step15
# Dataset: spider-test
# ============================================================================
set -e

# ============================================================================
# Check running from project root
# ============================================================================
if [ ! -f "src/eval/evaluation_bird_post.py" ]; then
    echo "ERROR: Please run this script from the project root directory"
    exit 1
fi

# ============================================================================
# Configuration
# ============================================================================
MODEL_PATH="checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DRGRPO-BASE/global_step_15_merged"
MODEL_SHORT="qwen7b"
ALGO="drgrpo_step15"
DATASET="spider-test"

# LIMIT configuration (inherited from environment)
LIMIT=${LIMIT:-0}
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi

# GPU configuration (inherited from environment)
GPU_IDS=${GPU_IDS:-"0,1"}
NUM_GPUS=$(echo $GPU_IDS | tr "," "\n" | wc -l)

# Paths
OUTPUT_DIR="eval_tmp/inference/one-pass/${LIMIT_PREFIX}${MODEL_SHORT}/drgrpo_step15/spider-test"
LOG_DIR="logs/one-pass/${LIMIT_PREFIX}${MODEL_SHORT}/drgrpo_step15/spider-test"

# Dataset specific paths
INPUT_FILE="data/Spider/test.json"
DATABASE_PATH="data/Spider/test_database"
TABLE_VALUE_CACHE="data/Spider/spidertest_db_id2sampled_db_values.json"
TABLE_INFO_CACHE="data/Spider/spidertest_db_id2db_info.json"
EVAL_SCRIPT="src/eval/evaluation_spider_post.py"

# Inference settings
TEMPERATURE=0.8
N=16
TP_SIZE=1

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

TIMESTAMP=$(date +'%Y%m%d-%H%M%S')

echo "================================================================================"
echo "Combined Inference + Evaluation"
echo "================================================================================"
echo "Model:    qwen7b-drgrpo_step15"
echo "Dataset:  spider-test"
echo "Output:   $OUTPUT_DIR"
echo "================================================================================"

# ============================================================================
# Phase 1: Inference
# ============================================================================
PRED_FILE="$OUTPUT_DIR/generated_sql.json"

if [ -f "$PRED_FILE" ]; then
    echo ""
    echo "[Phase 1] Inference - SKIPPED (predictions already exist)"
    echo "  File: $PRED_FILE"
else
    echo ""
    echo "[Phase 1] Inference - Starting..."
    echo "  Generating SQL predictions with N=$N candidates..."

    python src/inference/inference_dp.py \
        --nl2sql_ckpt_path "$MODEL_PATH" \
        --dataset_name "spider" \
        --input_file "$INPUT_FILE" \
        --output_file "$PRED_FILE" \
        --database_path "$DATABASE_PATH" \
        --gpu_ids $GPU_IDS --num_gpus $NUM_GPUS \
        --n $N \
        --temperature $TEMPERATURE \
        --output_format json \
        --table_value_cache_path "$TABLE_VALUE_CACHE" \
        --table_info_cache_path "$TABLE_INFO_CACHE" \
        --limit $LIMIT \
        2>&1 | tee "$LOG_DIR/inference-$TIMESTAMP.log"

    if [ ! -f "$PRED_FILE" ]; then
        echo "ERROR: Inference failed - prediction file not created"
        exit 1
    fi
    echo "[Phase 1] Inference - DONE"
fi

# ============================================================================
# Phase 2: Evaluation
# ============================================================================
echo ""
echo "[Phase 2] Evaluation - Starting..."
echo "  Computing all metrics (greedy, major voting, pass@k)..."

python $EVAL_SCRIPT \
    --pred "$PRED_FILE" \
    --gold "$INPUT_FILE" \
    --db_path "$DATABASE_PATH" \
    --save_dir "$OUTPUT_DIR" \
    --mode all_metrics \
    --sampling_num 16 \
    2>&1 | tee "$LOG_DIR/eval-$TIMESTAMP.log"

echo "[Phase 2] Evaluation - DONE"

# ============================================================================
# Summary
# ============================================================================
echo ""
echo "================================================================================"
echo "COMPLETED: qwen7b-drgrpo_step15 on spider-test"
echo "================================================================================"
echo "Predictions: $PRED_FILE"
echo "Results:     $OUTPUT_DIR"
echo "Logs:        $LOG_DIR"
echo "================================================================================"
