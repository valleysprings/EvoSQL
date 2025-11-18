#!/usr/bin/env python3
"""
Generate inference scripts for all merged checkpoints
"""

import os
from pathlib import Path

# Script template
SCRIPT_TEMPLATE = """#!/bin/bash

# --- Data Parallel 版本: 同时运行三个推理任务 ---
# 每张 GPU 加载一个完整模型，处理不同的数据
# 适合单卡能放下模型的情况（7B 模型推荐）

# --- 可配置变量 ---
export CUDA_VISIBLE_DEVICES={cuda_devices}

# 模型的完整本地路径
MODEL_ENV={model_path}
MODEL_NAME={model_name}

# --- 脚本固定参数 ---
NUM_GPUS={num_gpus}  # 使用的 GPU 数量（Data Parallel）
TEMPERATURE=0.8
N=16
OUTPUT_FORMAT=json

# --- 日志和输出配置 ---
LOG_PATH=logs/inference/${{MODEL_NAME}}
mkdir -p results
mkdir -p $LOG_PATH

TIMESTAMP=$(date +'%Y%m%d-%H%M%S')

# --- 任务 1: Spider Test ---
INPUT_FILE_1=data/Spider/test.json
DATABASE_PATH_1=data/Spider/test_database
OUTPUT_FILE_1=results/spidertest-dp-${{MODEL_NAME}}-generated_sql.$OUTPUT_FORMAT
TABLE_VALUE_CACHE_PATH_1=data/Spider/spidertest_db_id2sampled_db_values.json
TABLE_INFO_CACHE_PATH_1=data/Spider/spidertest_db_id2db_info.json
LOG_FILE_1="${{LOG_PATH}}/spidertest-${{MODEL_NAME}}-${{TIMESTAMP}}.log"

# --- 任务 2: Spider Dev ---
INPUT_FILE_2=data/Spider/dev.json
DATABASE_PATH_2=data/Spider/database
OUTPUT_FILE_2=results/spiderdev-dp-${{MODEL_NAME}}-generated_sql.$OUTPUT_FORMAT
TABLE_VALUE_CACHE_PATH_2=data/Spider/spiderdev_db_id2sampled_db_values.json
TABLE_INFO_CACHE_PATH_2=data/Spider/spiderdev_db_id2db_info.json
LOG_FILE_2="${{LOG_PATH}}/spiderdev-${{MODEL_NAME}}-${{TIMESTAMP}}.log"

# --- 任务 3: BIRD Dev ---
INPUT_FILE_3=data/BIRD/dev.json
DATABASE_PATH_3=data/BIRD/database
OUTPUT_FILE_3=results/birddev-dp-${{MODEL_NAME}}-generated_sql.$OUTPUT_FORMAT
TABLE_VALUE_CACHE_PATH_3=data/BIRD/bird_db_id2sampled_db_values.json
TABLE_INFO_CACHE_PATH_3=data/BIRD/bird_db_id2db_info.json
LOG_FILE_3="${{LOG_PATH}}/birddev-${{MODEL_NAME}}-${{TIMESTAMP}}.log"

# --- 启动三个并行推理任务 ---
echo "🚀 Starting 3 parallel Data Parallel inference tasks..."
echo "--------------------------------------------------"
echo "Model: ${{MODEL_NAME}}"
echo "Model Path: ${{MODEL_ENV}}"
echo "GPUs: $NUM_GPUS per task (Data Parallel)"
echo "--------------------------------------------------"

# 启动任务 1: Spider Test
echo "Starting Task 1: Spider Test"
nohup python src/inference_dp.py \\
    --nl2sql_ckpt_path $MODEL_ENV \\
    --dataset_name spider \\
    --input_file $INPUT_FILE_1 \\
    --output_file $OUTPUT_FILE_1 \\
    --database_path $DATABASE_PATH_1 \\
    --num_gpus $NUM_GPUS \\
    --gpu_ids $CUDA_VISIBLE_DEVICES \\
    --n $N \\
    --temperature $TEMPERATURE \\
    --output_format $OUTPUT_FORMAT \\
    --table_value_cache_path $TABLE_VALUE_CACHE_PATH_1 \\
    --table_info_cache_path $TABLE_INFO_CACHE_PATH_1 >> $LOG_FILE_1 2>&1 &
PID_1=$!
echo "  - PID: $PID_1"
echo "  - Log: $LOG_FILE_1"
echo ""
wait $PID_1
STATUS_1=$?
if [ $STATUS_1 -ne 0 ]; then
  echo "❌ Task 1 failed (exit $STATUS_1), stop."
  exit $STATUS_1
fi
echo "✅ Task 1 done."

# 启动任务 2: Spider Dev
echo "Starting Task 2: Spider Dev"
nohup python src/inference_dp.py \\
    --nl2sql_ckpt_path $MODEL_ENV \\
    --dataset_name spider \\
    --input_file $INPUT_FILE_2 \\
    --output_file $OUTPUT_FILE_2 \\
    --database_path $DATABASE_PATH_2 \\
    --num_gpus $NUM_GPUS \\
    --gpu_ids $CUDA_VISIBLE_DEVICES \\
    --n $N \\
    --temperature $TEMPERATURE \\
    --output_format $OUTPUT_FORMAT \\
    --table_value_cache_path $TABLE_VALUE_CACHE_PATH_2 \\
    --table_info_cache_path $TABLE_INFO_CACHE_PATH_2 >> $LOG_FILE_2 2>&1 &
PID_2=$!
echo "  - PID: $PID_2"
echo "  - Log: $LOG_FILE_2"
echo ""
wait $PID_2
STATUS_2=$?
if [ $STATUS_2 -ne 0 ]; then
  echo "❌ Task 2 failed (exit $STATUS_2), stop."
  exit $STATUS_2
fi
echo "✅ Task 2 done."

# 启动任务 3: BIRD Dev
echo "Starting Task 3: BIRD Dev"
nohup python src/inference_dp.py \\
    --nl2sql_ckpt_path $MODEL_ENV \\
    --dataset_name bird \\
    --input_file $INPUT_FILE_3 \\
    --output_file $OUTPUT_FILE_3 \\
    --database_path $DATABASE_PATH_3 \\
    --num_gpus $NUM_GPUS \\
    --gpu_ids $CUDA_VISIBLE_DEVICES \\
    --n $N \\
    --temperature $TEMPERATURE \\
    --output_format $OUTPUT_FORMAT \\
    --table_value_cache_path $TABLE_VALUE_CACHE_PATH_3 \\
    --table_info_cache_path $TABLE_INFO_CACHE_PATH_3 >> $LOG_FILE_3 2>&1 &
PID_3=$!
echo "  - PID: $PID_3"
echo "  - Log: $LOG_FILE_3"
echo ""
wait $PID_3

# --- 任务提交后给出提示信息 ---
echo "✅ All 3 tasks running successfully!"
echo "--------------------------------------------------"
echo "Monitor with:"
echo "  tail -f $LOG_FILE_1  # Spider Test"
echo "  tail -f $LOG_FILE_2  # Spider Dev"
echo "  tail -f $LOG_FILE_3  # BIRD Dev"
echo "--------------------------------------------------"
"""

# Configuration for trained models
TRAINED_CONFIGS = [
    # Qwen2.5-Coder-3B-Instruct
    {"base": "Qwen2.5-Coder-3B-Instruct", "algo": "DRGRPO", "steps": [15, 30, 90], "cuda": "6,7", "num_gpus": 2},
    {"base": "Qwen2.5-Coder-3B-Instruct", "algo": "GRPO", "steps": [15, 30, 90], "cuda": "6,7", "num_gpus": 2},
    {"base": "Qwen2.5-Coder-3B-Instruct", "algo": "DAPO", "steps": [15, 30], "cuda": "6,7", "num_gpus": 2},

    # Qwen2.5-Coder-7B-Instruct
    {"base": "Qwen2.5-Coder-7B-Instruct", "algo": "DRGRPO", "steps": [15, 30, 90], "cuda": "6,7", "num_gpus": 2},
    {"base": "Qwen2.5-Coder-7B-Instruct", "algo": "GRPO", "steps": [15, 30, 90], "cuda": "6,7", "num_gpus": 2},
    {"base": "Qwen2.5-Coder-7B-Instruct", "algo": "DAPO", "steps": [15, 30], "cuda": "6,7", "num_gpus": 2},

    # qwen3-30b
    {"base": "qwen3-30b", "algo": "DRGRPO", "steps": [15, 30], "cuda": "6,7", "num_gpus": 2},
    {"base": "qwen3-30b", "algo": "GRPO", "steps": [15, 30], "cuda": "6,7", "num_gpus": 2},
    {"base": "qwen3-30b", "algo": "DAPO", "steps": [15, 30], "cuda": "6,7", "num_gpus": 2},

    # qwen3-4b
    {"base": "qwen3-4b", "algo": "DRGRPO", "steps": [15, 30], "cuda": "6,7", "num_gpus": 2},
    {"base": "qwen3-4b", "algo": "GRPO", "steps": [15, 30], "cuda": "6,7", "num_gpus": 2},
    {"base": "qwen3-4b", "algo": "DAPO", "steps": [15, 30], "cuda": "6,7", "num_gpus": 2},
]

# Configuration for original base models from models/ directory
# Each origin model uses a single GPU, indexed from 0 to 7
ORIGIN_MODELS = [
    {"base": "Qwen2.5-Coder-3B-Instruct", "model_short": "qwen3B", "cuda": "0", "num_gpus": 1},
    {"base": "Qwen2.5-Coder-7B-Instruct", "model_short": "qwen7B", "cuda": "1", "num_gpus": 1},
    {"base": "qwen3-30b", "model_short": "qwen3_30b", "cuda": "2", "num_gpus": 1},
    {"base": "qwen3-4b", "model_short": "qwen3_4b", "cuda": "3", "num_gpus": 1},
    {"base": "OmniSQL7B", "model_short": "omni7B", "cuda": "4", "num_gpus": 1},
    {"base": "SQL3B", "model_short": "sql3B", "cuda": "5", "num_gpus": 1},
    {"base": "SQL7B", "model_short": "sql7B", "cuda": "6", "num_gpus": 1},
    {"base": "gpt-oss-20b", "model_short": "gptoss20b", "cuda": "7", "num_gpus": 1},
]

def get_model_short_name(base_model):
    """Get the short name for a model"""
    if base_model == "Qwen2.5-Coder-3B-Instruct":
        return "qwen3b"
    elif base_model == "Qwen2.5-Coder-7B-Instruct":
        return "qwen7b"
    elif base_model == "qwen3-30b":
        return "qwen3_30b"
    elif base_model == "qwen3-4b":
        return "qwen3_4b"
    elif base_model == "OmniSQL7B":
        return "omni7B"
    elif base_model == "SQL3B":
        return "sql3B"
    elif base_model == "SQL7B":
        return "sql7B"
    elif base_model == "gpt-oss-20b":
        return "gptoss20b"
    else:
        return base_model.replace("-", "_").lower()

def generate_scripts():
    """Generate all inference scripts"""
    base_dir = Path("/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2")
    inference_dir = base_dir / "sh" / "inference"
    inference_dir.mkdir(parents=True, exist_ok=True)

    generated_files = []

    # Generate scripts for trained models
    print("=" * 60)
    print("Generating inference scripts for TRAINED models...")
    print("=" * 60)

    for config in TRAINED_CONFIGS:
        base_model = config["base"]
        algo = config["algo"]
        steps = config["steps"]
        cuda_devices = config["cuda"]
        num_gpus = config["num_gpus"]

        base_short = get_model_short_name(base_model)

        # Create subdirectory for this model
        model_dir = inference_dir / base_short
        model_dir.mkdir(parents=True, exist_ok=True)

        for step in steps:
            # Determine checkpoint directory name
            if base_model == "qwen3-30b":
                # Handle both naming conventions
                ckpt_dir_1 = f"8GPU-qwen3-30b-{algo}-BASE"
                ckpt_dir_2 = f"8GPU-qwen3_30b-{algo}-BASE"
                model_path = f"checkpoints/{ckpt_dir_1}/global_step_{step}_merged"
                # Check which one exists
                if not (base_dir / "checkpoints" / ckpt_dir_1).exists():
                    model_path = f"checkpoints/{ckpt_dir_2}/global_step_{step}_merged"
            else:
                ckpt_dir = f"8GPU-{base_model}-{algo}-BASE"
                model_path = f"checkpoints/{ckpt_dir}/global_step_{step}_merged"

            algo_lower = algo.lower()
            model_name = f"{base_short}_{algo_lower}_step{step}"

            # Generate script filename
            script_name = f"{base_short}_{algo_lower}_step{step}_inference.sh"
            script_path = model_dir / script_name

            # Fill in template
            script_content = SCRIPT_TEMPLATE.format(
                cuda_devices=cuda_devices,
                model_path=model_path,
                model_name=model_name,
                num_gpus=num_gpus
            )

            # Write script
            script_path.write_text(script_content)
            script_path.chmod(0o755)  # Make executable

            generated_files.append(f"{base_short}/{script_name}")
            print(f"  Generated: {base_short}/{script_name}")

    # Generate scripts for origin models
    print("\n" + "=" * 60)
    print("Generating inference scripts for ORIGIN models...")
    print("=" * 60)

    for config in ORIGIN_MODELS:
        base_model = config["base"]
        base_short = config["model_short"]
        cuda_devices = config["cuda"]
        num_gpus = config["num_gpus"]

        # Create subdirectory for this model
        model_dir = inference_dir / base_short
        model_dir.mkdir(parents=True, exist_ok=True)

        # Model path points to models directory
        model_path = f"models/{base_model}"
        model_name = f"{base_short}_origin"

        # Generate script filename
        script_name = f"{base_short}_origin_inference.sh"
        script_path = model_dir / script_name

        # Fill in template
        script_content = SCRIPT_TEMPLATE.format(
            cuda_devices=cuda_devices,
            model_path=model_path,
            model_name=model_name,
            num_gpus=num_gpus
        )

        # Write script
        script_path.write_text(script_content)
        script_path.chmod(0o755)  # Make executable

        generated_files.append(f"{base_short}/{script_name}")
        print(f"  Generated: {base_short}/{script_name}")

    print("\n" + "=" * 60)
    print(f"✅ Generated {len(generated_files)} inference scripts in sh/inference/")
    print("=" * 60)
    return generated_files

if __name__ == "__main__":
    generate_scripts()
