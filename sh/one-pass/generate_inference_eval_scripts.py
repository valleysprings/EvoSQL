#!/usr/bin/env python3
"""
Generate combined inference + eval scripts for one-pass evaluation
Generates scripts that:
1. Run inference to generate SQL predictions
2. Run evaluation to compute all metrics
"""

import os
from pathlib import Path

# ============================================================================
# Configuration
# ============================================================================

# Base paths
PROJECT_ROOT = "/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2"

# Dataset configurations
DATASETS = {
    "bird": {
        "input_file": "data/BIRD/dev.json",
        "database_path": "data/BIRD/database",
        "table_value_cache": "data/BIRD/bird_db_id2sampled_db_values.json",
        "table_info_cache": "data/BIRD/bird_db_id2db_info.json",
        "eval_script": "src/eval/evaluation_bird_post.py",
    },
    "spider-dev": {
        "input_file": "data/Spider/dev.json",
        "database_path": "data/Spider/database",
        "table_value_cache": "data/Spider/spiderdev_db_id2sampled_db_values.json",
        "table_info_cache": "data/Spider/spiderdev_db_id2db_info.json",
        "eval_script": "src/eval/evaluation_spider_post.py",
    },
    "spider-test": {
        "input_file": "data/Spider/test.json",
        "database_path": "data/Spider/test_database",
        "table_value_cache": "data/Spider/spidertest_db_id2sampled_db_values.json",
        "table_info_cache": "data/Spider/spidertest_db_id2db_info.json",
        "eval_script": "src/eval/evaluation_spider_post.py",
    },
}

# Trained model configurations
TRAINED_CONFIGS = [
    # qwen3-4b
    {"base": "qwen3-4b", "short": "qwen3-4b", "algo": "grpo", "steps": [15, 30], "gpus": 1},
    {"base": "qwen3-4b", "short": "qwen3-4b", "algo": "drgrpo", "steps": [15, 30], "gpus": 1},
    {"base": "qwen3-4b", "short": "qwen3-4b", "algo": "dapo", "steps": [15, 30], "gpus": 1},

    # qwen3b (Qwen2.5-Coder-3B-Instruct)
    {"base": "Qwen2.5-Coder-3B-Instruct", "short": "qwen3b", "algo": "grpo", "steps": [15, 30], "gpus": 1},
    {"base": "Qwen2.5-Coder-3B-Instruct", "short": "qwen3b", "algo": "drgrpo", "steps": [15, 30], "gpus": 1},
    {"base": "Qwen2.5-Coder-3B-Instruct", "short": "qwen3b", "algo": "dapo", "steps": [15, 30], "gpus": 1},

    # qwen7b (Qwen2.5-Coder-7B-Instruct)
    {"base": "Qwen2.5-Coder-7B-Instruct", "short": "qwen7b", "algo": "grpo", "steps": [15, 30], "gpus": 1},
    {"base": "Qwen2.5-Coder-7B-Instruct", "short": "qwen7b", "algo": "drgrpo", "steps": [15, 30], "gpus": 1},
    {"base": "Qwen2.5-Coder-7B-Instruct", "short": "qwen7b", "algo": "dapo", "steps": [15, 30], "gpus": 1},

    # qwen3-30b
    {"base": "qwen3-30b", "short": "qwen3-30b", "algo": "grpo", "steps": [15, 30], "gpus": 2},
    {"base": "qwen3-30b", "short": "qwen3-30b", "algo": "drgrpo", "steps": [15, 30], "gpus": 2},
    {"base": "qwen3-30b", "short": "qwen3-30b", "algo": "dapo", "steps": [15, 30], "gpus": 2},
]

# Origin model configurations (base models without training)
ORIGIN_MODELS = [
    {"base": "qwen3-4b", "short": "qwen3-4b", "gpus": 1},
    {"base": "Qwen2.5-Coder-3B-Instruct", "short": "qwen3b", "gpus": 1},
    {"base": "Qwen2.5-Coder-7B-Instruct", "short": "qwen7b", "gpus": 1},
    {"base": "qwen3-30b", "short": "qwen3-30b", "gpus": 2},
    {"base": "OmniSQL7B", "short": "omni7b", "gpus": 1},
    {"base": "SQL3B", "short": "sql3b", "gpus": 1},
    {"base": "SQL7B", "short": "sql7b", "gpus": 1},
    {"base": "gpt-oss-20b", "short": "gptoss20b", "gpus": 2},
]

# ============================================================================
# Script Template
# ============================================================================

SCRIPT_TEMPLATE = '''#!/bin/bash
# ============================================================================
# Combined Inference + Evaluation Script
# ============================================================================
# Model: {model_display}
# Dataset: {dataset}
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
MODEL_PATH="{model_path}"
MODEL_SHORT="{model_short}"
ALGO="{algo}"
DATASET="{dataset}"

# Paths
OUTPUT_DIR="eval_tmp/inference/one-pass/${{MODEL_SHORT}}/{algo_dir}/{dataset}"
LOG_DIR="logs/one-pass/${{MODEL_SHORT}}/{algo_dir}/{dataset}"

# Dataset specific paths
INPUT_FILE="{input_file}"
DATABASE_PATH="{database_path}"
TABLE_VALUE_CACHE="{table_value_cache}"
TABLE_INFO_CACHE="{table_info_cache}"
EVAL_SCRIPT="{eval_script}"

# Inference settings
TEMPERATURE=0.8
N=16
TP_SIZE={tp_size}

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

TIMESTAMP=$(date +'%Y%m%d-%H%M%S')

echo "================================================================================"
echo "Combined Inference + Evaluation"
echo "================================================================================"
echo "Model:    {model_display}"
echo "Dataset:  {dataset}"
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

    python src/inference/inference.py \\
        --nl2sql_ckpt_path "$MODEL_PATH" \\
        --dataset_name "{dataset_name}" \\
        --input_file "$INPUT_FILE" \\
        --output_file "$PRED_FILE" \\
        --database_path "$DATABASE_PATH" \\
        --tensor_parallel_size $TP_SIZE \\
        --n $N \\
        --temperature $TEMPERATURE \\
        --output_format json \\
        --table_value_cache_path "$TABLE_VALUE_CACHE" \\
        --table_info_cache_path "$TABLE_INFO_CACHE" \\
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

python $EVAL_SCRIPT \\
    --pred "$PRED_FILE" \\
    --gold "$INPUT_FILE" \\
    --db_path "$DATABASE_PATH" \\
    --save_dir "$OUTPUT_DIR" \\
    --mode all_metrics \\
    --sampling_num 16 \\
    2>&1 | tee "$LOG_DIR/eval-$TIMESTAMP.log"

echo "[Phase 2] Evaluation - DONE"

# ============================================================================
# Summary
# ============================================================================
echo ""
echo "================================================================================"
echo "COMPLETED: {model_display} on {dataset}"
echo "================================================================================"
echo "Predictions: $PRED_FILE"
echo "Results:     $OUTPUT_DIR"
echo "Logs:        $LOG_DIR"
echo "================================================================================"
'''

# ============================================================================
# Script Generation Functions
# ============================================================================

def get_checkpoint_path(base_model, algo, step):
    """Get checkpoint path for a trained model"""
    algo_upper = algo.upper()
    if base_model == "qwen3-30b":
        # Try both naming conventions
        return f"checkpoints/8GPU-qwen3-30b-{algo_upper}-BASE/global_step_{step}_merged"
    elif base_model == "qwen3-4b":
        return f"checkpoints/8GPU-qwen3-4b-{algo_upper}-BASE/global_step_{step}_merged"
    elif base_model == "Qwen2.5-Coder-3B-Instruct":
        return f"checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-{algo_upper}-BASE/global_step_{step}_merged"
    elif base_model == "Qwen2.5-Coder-7B-Instruct":
        return f"checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-{algo_upper}-BASE/global_step_{step}_merged"
    else:
        return f"checkpoints/8GPU-{base_model}-{algo_upper}-BASE/global_step_{step}_merged"


def get_origin_model_path(base_model):
    """Get path for origin (base) model"""
    return f"models/{base_model}"


def generate_script(model_path, model_short, algo, dataset, tp_size):
    """Generate a single inference+eval script"""
    dataset_config = DATASETS[dataset]

    # Determine algo directory name
    if algo == "origin":
        algo_dir = "origin"
        model_display = f"{model_short} (origin)"
    else:
        algo_dir = algo
        model_display = f"{model_short}-{algo}"

    # Dataset name for inference script
    if dataset.startswith("spider"):
        dataset_name = "spider"
    else:
        dataset_name = "bird"

    return SCRIPT_TEMPLATE.format(
        model_path=model_path,
        model_short=model_short,
        model_display=model_display,
        algo=algo,
        algo_dir=algo_dir,
        dataset=dataset,
        dataset_name=dataset_name,
        input_file=dataset_config["input_file"],
        database_path=dataset_config["database_path"],
        table_value_cache=dataset_config["table_value_cache"],
        table_info_cache=dataset_config["table_info_cache"],
        eval_script=dataset_config["eval_script"],
        tp_size=tp_size,
    )


def main():
    """Generate all inference+eval scripts"""
    base_dir = Path(PROJECT_ROOT)
    output_dir = base_dir / "sh" / "one-pass"
    output_dir.mkdir(parents=True, exist_ok=True)

    generated = []

    print("=" * 70)
    print("Generating Combined Inference + Eval Scripts")
    print("=" * 70)

    # Generate scripts for trained models
    print("\n[Trained Models]")
    for config in TRAINED_CONFIGS:
        model_short = config["short"]
        algo = config["algo"]
        gpus = config["gpus"]

        for step in config["steps"]:
            model_path = get_checkpoint_path(config["base"], algo, step)
            algo_step = f"{algo}_step{step}"

            # Create model directory
            model_dir = output_dir / model_short / algo_step
            model_dir.mkdir(parents=True, exist_ok=True)

            for dataset in ["bird", "spider-dev", "spider-test"]:
                script_content = generate_script(
                    model_path=model_path,
                    model_short=model_short,
                    algo=algo_step,
                    dataset=dataset,
                    tp_size=gpus,
                )

                script_name = f"{dataset}.sh"
                script_path = model_dir / script_name
                script_path.write_text(script_content)
                script_path.chmod(0o755)

                rel_path = script_path.relative_to(output_dir)
                generated.append(str(rel_path))
                print(f"  {rel_path}")

    # Generate scripts for origin models
    print("\n[Origin Models]")
    for config in ORIGIN_MODELS:
        model_short = config["short"]
        model_path = get_origin_model_path(config["base"])
        gpus = config["gpus"]

        # Create model directory
        model_dir = output_dir / model_short / "origin"
        model_dir.mkdir(parents=True, exist_ok=True)

        for dataset in ["bird", "spider-dev", "spider-test"]:
            script_content = generate_script(
                model_path=model_path,
                model_short=model_short,
                algo="origin",
                dataset=dataset,
                tp_size=gpus,
            )

            script_name = f"{dataset}.sh"
            script_path = model_dir / script_name
            script_path.write_text(script_content)
            script_path.chmod(0o755)

            rel_path = script_path.relative_to(output_dir)
            generated.append(str(rel_path))
            print(f"  {rel_path}")

    print("\n" + "=" * 70)
    print(f"Generated {len(generated)} scripts in sh/one-pass/")
    print("=" * 70)

    # Generate batch runner
    generate_batch_runner(output_dir, generated)

    return generated


def generate_batch_runner(output_dir, scripts):
    """Generate batch runner scripts"""

    # Group scripts by dataset
    bird_scripts = [s for s in scripts if "bird.sh" in s]
    spider_dev_scripts = [s for s in scripts if "spider-dev.sh" in s]
    spider_test_scripts = [s for s in scripts if "spider-test.sh" in s]

    batch_template = '''#!/bin/bash
# ============================================================================
# Batch Runner: {title}
# ============================================================================
# Runs all {dataset} inference+eval scripts sequentially
# ============================================================================
set -e

cd "$(dirname "$0")/../.."  # Go to project root from sh/one-pass/

echo "================================================================================"
echo "Batch Runner: {title}"
echo "================================================================================"
echo "Total scripts: {count}"
echo "================================================================================"

SCRIPTS=(
{script_list}
)

for i in "${{!SCRIPTS[@]}}"; do
    script="${{SCRIPTS[$i]}}"
    echo ""
    echo "================================================================================"
    echo "[$(($i + 1))/{count}] Running: $script"
    echo "================================================================================"
    bash "sh/one-pass/$script"
done

echo ""
echo "================================================================================"
echo "ALL {dataset} evaluations completed!"
echo "================================================================================"
'''

    # Generate batch runners
    for dataset, script_list, title in [
        ("bird", bird_scripts, "BIRD Evaluations"),
        ("spider-dev", spider_dev_scripts, "Spider Dev Evaluations"),
        ("spider-test", spider_test_scripts, "Spider Test Evaluations"),
    ]:
        script_list_str = "\n".join([f'    "{s}"' for s in script_list])

        content = batch_template.format(
            title=title,
            dataset=dataset,
            count=len(script_list),
            script_list=script_list_str,
        )

        runner_path = output_dir / f"run_all_{dataset.replace('-', '_')}.sh"
        runner_path.write_text(content)
        runner_path.chmod(0o755)
        print(f"Generated batch runner: {runner_path.name}")


if __name__ == "__main__":
    main()
