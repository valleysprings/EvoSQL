#!/usr/bin/env python3
"""
Generate evaluation scripts for all origin models
"""

from pathlib import Path

# Spider evaluation script template
SPIDER_TEMPLATE = """#!/bin/bash
echo "Evaluating Spider dataset..."

MODES=("dev" "test")

for MODE in "${{MODES[@]}}"; do

    if [ "$MODE" = "dev" ]; then
        DB=../../../data/Spider/database
        PRED_SQL=/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/results/spiderdev-dp-{model_name}_origin-generated_sql.json
        GOLD_SQL=/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/data/Spider/dev_gold.sql
        TABLE=/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/data/Spider/tables.json
    elif [ "$MODE" = "test" ]; then
        DB=../../../data/Spider/test_database
        PRED_SQL=/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/results/spidertest-dp-{model_name}_origin-generated_sql.json
        GOLD_SQL=/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/data/Spider/test_gold.sql
        TABLE=/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/data/Spider/test_tables.json
    else
        echo "Only support dev or test mode for Spider"
        exit 1
    fi

    ETYPE=all
    PLUG_VALUE=false
    KEEP_DISTINCT=false
    PROGRESS_BAR_FOR_EACH_DATAPOINT=false
    SAVE_DIR=spider

    nohup python ../../../src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode greedy_search \\
        --save_pred_sqls False \\
        --save_dir $SAVE_DIR >> log/spider/origin/{model_name}/${{MODE}}_spider-{display_name}-gre.log 2>&1 < /dev/null &

    nohup python /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode major_voting \\
        --save_pred_sqls False \\
        --sampling_num 4 \\
        --save_dir $SAVE_DIR >> log/spider/origin/{model_name}/${{MODE}}_spider-{display_name}-4.log 2>&1 < /dev/null &

    nohup python /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode major_voting \\
        --save_pred_sqls False \\
        --sampling_num 8 \\
        --save_dir $SAVE_DIR >> log/spider/origin/{model_name}/${{MODE}}_spider-{display_name}-8.log 2>&1 < /dev/null &

    nohup python /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode major_voting \\
        --save_pred_sqls False \\
        --sampling_num 16 \\
        --save_dir $SAVE_DIR >> log/spider/origin/{model_name}/${{MODE}}_spider-{display_name}-16.log 2>&1 < /dev/null &

    nohup python /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode pass_at_k \\
        --save_pred_sqls False \\
        --k 1 \\
        --save_dir $SAVE_DIR >> log/spider/origin/{model_name}/${{MODE}}_spider-{display_name}-pass@1.log 2>&1 < /dev/null &

    nohup python /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode pass_at_k \\
        --save_pred_sqls False \\
        --k 4 \\
        --save_dir $SAVE_DIR >> log/spider/origin/{model_name}/${{MODE}}_spider-{display_name}-pass@4.log 2>&1 < /dev/null &

    nohup python /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode pass_at_k \\
        --save_pred_sqls False \\
        --k 8 \\
        --save_dir $SAVE_DIR >> log/spider/origin/{model_name}/${{MODE}}_spider-{display_name}-pass@8.log 2>&1 < /dev/null &

    nohup python /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode pass_at_k \\
        --save_pred_sqls False \\
        --k 16 \\
        --save_dir $SAVE_DIR >> log/spider/origin/{model_name}/${{MODE}}_spider-{display_name}-pass@16.log 2>&1 < /dev/null &
done


"""

# BIRD evaluation script template
BIRD_TEMPLATE = """#!/bin/bash
# ============================================================================
# Optimized BIRD Evaluation - {display_name} origin
# ============================================================================
# Uses all_metrics mode to compute all metrics in one efficient run:
#   - Greedy Search
#   - Major Voting (k=4, 8, 16)
#   - Pass@k (k=1, 4, 8, 16)
#
# Performance: 32 CPUs, 60s timeout, ~30-45 min for full evaluation
# ============================================================================

MODEL_NAME="{model_name}"
ALGO="origin"
STEP=""

PRED_SQL_PATH="../../../results/birddev-dp-${{MODEL_NAME}}_origin-generated_sql.json"
GROUND_TRUTH_JSON_PATH="../../../data/BIRD/dev.json"
DB_ROOT_PATH="../../../data/BIRD/database"
LOG_DIR="log/bird/origin/{model_name}"

mkdir -p $LOG_DIR

echo "================================================================================"
echo "BIRD Evaluation (OPTIMIZED) - {display_name} origin"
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

nohup python ../../../src/evaluation_bird_post.py \\
    --pred $PRED_SQL_PATH \\
    --gold $GROUND_TRUTH_JSON_PATH \\
    --db_path $DB_ROOT_PATH \\
    --mode all_metrics \\
    --sampling_num 16 \\
    >> $LOG_DIR/bird-${{MODEL_NAME}}-all_metrics.log 2>&1 < /dev/null &

EVAL_PID=$!

echo ""
echo "✓ Evaluation started in background (PID: $EVAL_PID)"
echo "  Log:     $LOG_DIR/bird-${{MODEL_NAME}}-all_metrics.log"
echo "  Summary: ${{PRED_SQL_PATH%.json}}_all_metrics_summary.txt"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_DIR/bird-${{MODEL_NAME}}-all_metrics.log"
echo ""
echo "Check if running:"
echo "  ps -p $EVAL_PID"
"""

# Origin models configuration
ORIGIN_MODELS = [
    {"model_name": "qwen3B", "display_name": "qwen3B"},
    {"model_name": "qwen7B", "display_name": "qwen7B"},
    {"model_name": "qwen3_30b", "display_name": "qwen3-30b"},
    {"model_name": "qwen3_4b", "display_name": "qwen3-4b"},
    {"model_name": "omni7B", "display_name": "omni7B"},
    {"model_name": "sql3B", "display_name": "sql3B"},
    {"model_name": "sql7B", "display_name": "sql7B"},
    {"model_name": "gptoss20b", "display_name": "gptoss20b"},
]

def generate_scripts():
    """Generate evaluation scripts for all origin models"""
    base_dir = Path("/mnt/shared-storage-user/formalverification-shared/jiawei/simple_pj_SQL/SQL-R2/eval")
    origin_dir = base_dir / "script" / "origin"
    origin_dir.mkdir(parents=True, exist_ok=True)

    # Create log directories
    log_spider_origin = base_dir / "log" / "spider" / "origin"
    log_bird_origin = base_dir / "log" / "bird" / "origin"

    generated_files = []

    print("=" * 60)
    print("Generating evaluation scripts for ORIGIN models...")
    print("=" * 60)

    for config in ORIGIN_MODELS:
        model_name = config["model_name"]
        display_name = config["display_name"]

        # Create log subdirectories for this model
        (log_spider_origin / model_name).mkdir(parents=True, exist_ok=True)
        (log_bird_origin / model_name).mkdir(parents=True, exist_ok=True)

        # Generate Spider evaluation script
        spider_script_name = f"eval_spider-{display_name}-origin.sh"
        spider_script_path = origin_dir / spider_script_name
        spider_content = SPIDER_TEMPLATE.format(
            model_name=model_name,
            display_name=display_name
        )
        spider_script_path.write_text(spider_content)
        spider_script_path.chmod(0o755)
        generated_files.append(spider_script_name)
        print(f"  Generated: {spider_script_name}")

        # Generate BIRD evaluation script
        bird_script_name = f"eval_bird-{display_name}-origin.sh"
        bird_script_path = origin_dir / bird_script_name
        bird_content = BIRD_TEMPLATE.format(
            model_name=model_name,
            display_name=display_name
        )
        bird_script_path.write_text(bird_content)
        bird_script_path.chmod(0o755)
        generated_files.append(bird_script_name)
        print(f"  Generated: {bird_script_name}")

    print("\n" + "=" * 60)
    print(f"✅ Generated {len(generated_files)} evaluation scripts in eval/script/origin/")
    print("=" * 60)
    return generated_files

if __name__ == "__main__":
    generate_scripts()
