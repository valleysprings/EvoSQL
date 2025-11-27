#!/bin/bash

# --- Data Parallel 版本: 同时运行三个推理任务 ---
# 每张 GPU 加载一个完整模型，处理不同的数据
# 适合单卡能放下模型的情况（7B 模型推荐）

# --- 可配置变量 ---
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 模型的完整本地路径
MODEL_ENV=checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-DAPO-BASE/global_step_30_merged
MODEL_NAME=qwen3b_dapo_step30

# --- 脚本固定参数 ---
NUM_GPUS=8  # 使用的 GPU 数量（Data Parallel）
TEMPERATURE=0.8
N=16
OUTPUT_FORMAT=json

# --- 日志和输出配置 ---
LOG_PATH=logs/inference/${MODEL_NAME}
mkdir -p results
mkdir -p $LOG_PATH

TIMESTAMP=$(date +'%Y%m%d-%H%M%S')

# --- 任务 1: Spider Test ---
INPUT_FILE_1=data/Spider/test.json
DATABASE_PATH_1=data/Spider/test_database
OUTPUT_FILE_1=results/spidertest-dp-${MODEL_NAME}-generated_sql.$OUTPUT_FORMAT
TABLE_VALUE_CACHE_PATH_1=data/Spider/spidertest_db_id2sampled_db_values.json
TABLE_INFO_CACHE_PATH_1=data/Spider/spidertest_db_id2db_info.json
LOG_FILE_1="${LOG_PATH}/spidertest-${MODEL_NAME}-${TIMESTAMP}.log"

# --- 任务 2: Spider Dev ---
INPUT_FILE_2=data/Spider/dev.json
DATABASE_PATH_2=data/Spider/database
OUTPUT_FILE_2=results/spiderdev-dp-${MODEL_NAME}-generated_sql.$OUTPUT_FORMAT
TABLE_VALUE_CACHE_PATH_2=data/Spider/spiderdev_db_id2sampled_db_values.json
TABLE_INFO_CACHE_PATH_2=data/Spider/spiderdev_db_id2db_info.json
LOG_FILE_2="${LOG_PATH}/spiderdev-${MODEL_NAME}-${TIMESTAMP}.log"

# --- 任务 3: BIRD Dev ---
INPUT_FILE_3=data/BIRD/dev.json
DATABASE_PATH_3=data/BIRD/database
OUTPUT_FILE_3=results/birddev-dp-${MODEL_NAME}-generated_sql.$OUTPUT_FORMAT
TABLE_VALUE_CACHE_PATH_3=data/BIRD/bird_db_id2sampled_db_values.json
TABLE_INFO_CACHE_PATH_3=data/BIRD/bird_db_id2db_info.json
LOG_FILE_3="${LOG_PATH}/birddev-${MODEL_NAME}-${TIMESTAMP}.log"

# --- 启动三个并行推理任务 ---
echo "🚀 Starting 3 parallel Data Parallel inference tasks..."
echo "--------------------------------------------------"
echo "Model: ${MODEL_NAME}"
echo "Model Path: ${MODEL_ENV}"
echo "GPUs: $NUM_GPUS per task (Data Parallel)"
echo "--------------------------------------------------"

# 启动任务 1: Spider Test
echo "Starting Task 1: Spider Test"
nohup python src/inference/inference_dp.py \
    --nl2sql_ckpt_path $MODEL_ENV \
    --dataset_name spider \
    --input_file $INPUT_FILE_1 \
    --output_file $OUTPUT_FILE_1 \
    --database_path $DATABASE_PATH_1 \
    --num_gpus $NUM_GPUS \
    --gpu_ids $CUDA_VISIBLE_DEVICES \
    --n $N \
    --temperature $TEMPERATURE \
    --output_format $OUTPUT_FORMAT \
    --table_value_cache_path $TABLE_VALUE_CACHE_PATH_1 \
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
nohup python src/inference/inference_dp.py \
    --nl2sql_ckpt_path $MODEL_ENV \
    --dataset_name spider \
    --input_file $INPUT_FILE_2 \
    --output_file $OUTPUT_FILE_2 \
    --database_path $DATABASE_PATH_2 \
    --num_gpus $NUM_GPUS \
    --gpu_ids $CUDA_VISIBLE_DEVICES \
    --n $N \
    --temperature $TEMPERATURE \
    --output_format $OUTPUT_FORMAT \
    --table_value_cache_path $TABLE_VALUE_CACHE_PATH_2 \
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
nohup python src/inference/inference_dp.py \
    --nl2sql_ckpt_path $MODEL_ENV \
    --dataset_name bird \
    --input_file $INPUT_FILE_3 \
    --output_file $OUTPUT_FILE_3 \
    --database_path $DATABASE_PATH_3 \
    --num_gpus $NUM_GPUS \
    --gpu_ids $CUDA_VISIBLE_DEVICES \
    --n $N \
    --temperature $TEMPERATURE \
    --output_format $OUTPUT_FORMAT \
    --table_value_cache_path $TABLE_VALUE_CACHE_PATH_3 \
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
