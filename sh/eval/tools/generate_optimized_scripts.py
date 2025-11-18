#!/usr/bin/env python3
"""
Generate optimized evaluation scripts for all model/algorithm/step combinations
"""

import os

# Configuration
MODELS = {
    'qwen3B': 'qwen3b',  # file_name (lowercase for paths)
    'qwen7B': 'qwen7b',
    'qwen3-4b': 'qwen3_4b',
    'qwen3-30b': 'qwen3-30b',
}

# Display names for logs (uppercase B)
DISPLAY_NAMES = {
    'qwen3B': 'qwen3B',
    'qwen7B': 'qwen7B',
    'qwen3-4b': 'qwen3_4b',
    'qwen3-30b': 'qwen3-30b',
}

ALGORITHMS = ['grpo', 'drgrpo']
STEPS = ['step15', 'step30', 'step90']

BASE_DIR = "/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2"

# BIRD evaluation script template
BIRD_TEMPLATE = '''#!/bin/bash
# ============================================================================
# Optimized BIRD Evaluation - {model_display} {algo} {step}
# ============================================================================
# Uses all_metrics mode to compute all metrics in one efficient run:
#   - Greedy Search
#   - Major Voting (k=4, 8, 16)
#   - Pass@k (k=1, 4, 8, 16)
#
# Performance: 32 CPUs, 60s timeout, ~30-45 min for full evaluation
# ============================================================================

MODEL_NAME="{model_file}"
ALGO="{algo}"
STEP="{step}"

PRED_SQL_PATH="{base_dir}/results/birddev-dp-${{MODEL_NAME}}_${{ALGO}}_${{STEP}}-generated_sql.json"
GROUND_TRUTH_JSON_PATH="{base_dir}/data/BIRD/dev.json"
DB_ROOT_PATH="{base_dir}/data/BIRD/database"
LOG_DIR="log/bird/${{ALGO}}/${{STEP}}"

mkdir -p $LOG_DIR

echo "================================================================================"
echo "BIRD Evaluation (OPTIMIZED) - {model_display} $ALGO $STEP"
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

nohup python {base_dir}/src/evaluation_bird_post.py \\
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
'''

# Spider evaluation script template
SPIDER_TEMPLATE = '''#!/bin/bash
echo "Evaluating Spider dataset..."

MODES=("dev" "test")

for MODE in "${{MODES[@]}}"; do

    if [ "$MODE" = "dev" ]; then
        DB={base_dir}/data/Spider/database
        PRED_SQL={base_dir}/results/spiderdev-dp-{model_file}_{algo}_{step}-generated_sql.json
        GOLD_SQL={base_dir}/data/Spider/dev_gold.sql
        TABLE={base_dir}/data/Spider/tables.json
    elif [ "$MODE" = "test" ]; then
        DB={base_dir}/data/Spider/test_database
        PRED_SQL={base_dir}/results/spidertest-dp-{model_file}_{algo}_{step}-generated_sql.json
        GOLD_SQL={base_dir}/data/Spider/test_gold.sql
        TABLE={base_dir}/data/Spider/test_tables.json
    else
        echo "Only support dev or test mode for Spider"
        exit 1
    fi

    ETYPE=all
    PLUG_VALUE=false
    KEEP_DISTINCT=false
    PROGRESS_BAR_FOR_EACH_DATAPOINT=false
    SAVE_DIR=spider

    nohup python {base_dir}/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode greedy_search \\
        --save_pred_sqls False \\
        --save_dir $SAVE_DIR >> log/spider/{algo}/{step}/${{MODE}}_spider-{model_display}-gre.log 2>&1 < /dev/null &

    nohup python {base_dir}/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode major_voting \\
        --save_pred_sqls False \\
        --sampling_num 4 \\
        --save_dir $SAVE_DIR >> log/spider/{algo}/{step}/${{MODE}}_spider-{model_display}-4.log 2>&1 < /dev/null &

    nohup python {base_dir}/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode major_voting \\
        --save_pred_sqls False \\
        --sampling_num 8 \\
        --save_dir $SAVE_DIR >> log/spider/{algo}/{step}/${{MODE}}_spider-{model_display}-8.log 2>&1 < /dev/null &

    nohup python {base_dir}/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode major_voting \\
        --save_pred_sqls False \\
        --sampling_num 16 \\
        --save_dir $SAVE_DIR >> log/spider/{algo}/{step}/${{MODE}}_spider-{model_display}-16.log 2>&1 < /dev/null &

    nohup python {base_dir}/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode pass_at_k \\
        --save_pred_sqls False \\
        --k 1 \\
        --save_dir $SAVE_DIR >> log/spider/{algo}/{step}/${{MODE}}_spider-{model_display}-pass@1.log 2>&1 < /dev/null &

    nohup python {base_dir}/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode pass_at_k \\
        --save_pred_sqls False \\
        --k 4 \\
        --save_dir $SAVE_DIR >> log/spider/{algo}/{step}/${{MODE}}_spider-{model_display}-pass@4.log 2>&1 < /dev/null &

    nohup python {base_dir}/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode pass_at_k \\
        --save_pred_sqls False \\
        --k 8 \\
        --save_dir $SAVE_DIR >> log/spider/{algo}/{step}/${{MODE}}_spider-{model_display}-pass@8.log 2>&1 < /dev/null &

    nohup python {base_dir}/src/evaluation_spider_post.py \\
        --pred $PRED_SQL \\
        --gold $GOLD_SQL \\
        --db_path $DB/ \\
        --table $TABLE \\
        --mode pass_at_k \\
        --save_pred_sqls False \\
        --k 16 \\
        --save_dir $SAVE_DIR >> log/spider/{algo}/{step}/${{MODE}}_spider-{model_display}-pass@16.log 2>&1 < /dev/null &
done


'''

def generate_scripts():
    """Generate all evaluation scripts"""
    script_dir = os.path.dirname(os.path.abspath(__file__))

    generated_count = 0

    # Generate BIRD scripts
    for model_display, model_file in MODELS.items():
        for algo in ALGORITHMS:
            for step in STEPS:
                script_name = f"eval_bird-{model_display}-{algo}-{step}.sh"
                script_path = os.path.join(script_dir, script_name)

                content = BIRD_TEMPLATE.format(
                    model_display=model_display,
                    model_file=model_file,
                    algo=algo,
                    step=step,
                    base_dir=BASE_DIR
                )

                with open(script_path, 'w') as f:
                    f.write(content)

                os.chmod(script_path, 0o755)
                generated_count += 1
                print(f"Generated: {script_name}")

    # Generate Spider scripts
    for model_display, model_file in MODELS.items():
        for algo in ALGORITHMS:
            for step in STEPS:
                script_name = f"eval_spider-{model_display}-{algo}-{step}.sh"
                script_path = os.path.join(script_dir, script_name)

                content = SPIDER_TEMPLATE.format(
                    model_display=DISPLAY_NAMES[model_display],  # Use display name for logs
                    model_file=model_file,  # Use file name for paths
                    algo=algo,
                    step=step,
                    base_dir=BASE_DIR
                )

                with open(script_path, 'w') as f:
                    f.write(content)

                os.chmod(script_path, 0o755)
                generated_count += 1
                print(f"Generated: {script_name}")

    print(f"\n✓ Generated {generated_count} optimized evaluation scripts")
    print(f"  BIRD scripts: {len(MODELS) * len(ALGORITHMS) * len(STEPS)}")
    print(f"  Spider scripts: {len(MODELS) * len(ALGORITHMS) * len(STEPS)}")

if __name__ == "__main__":
    generate_scripts()
