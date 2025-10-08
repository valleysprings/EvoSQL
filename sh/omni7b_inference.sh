#!/bin/bash

# --- 可配置变量 ---
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 模型的完整本地路径
MODEL_ENV=models/OmniSQL7B # <<< 请务必确认这是您模型的正确路径
DATASET=spider # [bird, spider]
MODE=test # [dev, test], 只有 spider 有 test 模式

# --- 脚本固定参数 ---
NUM_GPUS=4
TEMPERATURE=0.8
N=16
OUTPUT_FORMAT=json

# --- 新增：日志和输出配置 ---
LOG_PATH=logs  # <<< 新增: 定义一个存放日志的根目录
OUTPUT_FILE_NAME=${MODEL_ENV##*/}-generated_sql.$OUTPUT_FORMAT # <<< 优化: 文件名只使用模型文件夹名，更简洁
LOG_FILE="${LOG_PATH}/${DATASET}-${MODE}-$(date +'%Y%m%d-%H%M%S').log" # <<< 新增: 动态生成带时间戳的日志文件名

# --- 自动创建目录 ---
mkdir -p results # 确保 results 目录存在
mkdir -p $LOG_PATH # <<< 新增: 确保 logs 目录存在

# --- 自动根据数据集设置文件路径 ---
# (这部分逻辑和之前一样，保持不变)
if [ "$DATASET" = "spider" ]; then
    if [ "$MODE" = "test" ]; then
        INPUT_FILE=data/Spider/test.json
        DATABASE_PATH=data/Spider/test_database
        OUTPUT_FILE=results/spidertest-$OUTPUT_FILE_NAME
        TABLE_VALUE_CACHE_PATH=data/Spider/spidertest_db_id2sampled_db_values.json
        TABLE_INFO_CACHE_PATH=data/Spider/spidertest_db_id2db_info.json
    elif [ "$MODE" = "dev" ]; then
        INPUT_FILE=data/Spider/dev.json
        DATABASE_PATH=data/Spider/database
        OUTPUT_FILE=results/spiderdev-$OUTPUT_FILE_NAME
        TABLE_VALUE_CACHE_PATH=data/Spider/spiderdev_db_id2sampled_db_values.json
        TABLE_INFO_CACHE_PATH=data/Spider/spiderdev_db_id2db_info.json
    fi
elif [ "$DATASET" = "bird" ]; then
    if [ "$MODE" = "dev" ]; then
        INPUT_FILE=data/BIRD/dev.json
        DATABASE_PATH=data/BIRD/database
        OUTPUT_FILE=results/birddev-$OUTPUT_FILE_NAME
        TABLE_VALUE_CACHE_PATH=data/BIRD/bird_db_id2sampled_db_values.json
        TABLE_INFO_CACHE_PATH=data/BIRD/bird_db_id2db_info.json
    else
        echo "BIRD dataset only supports dev mode for this script."
        exit 1
    fi
else
    echo "Dataset not supported. Please use 'spider' or 'bird'."
    exit 1
fi


# --- 核心修改：使用 nohup 和 & 在后台运行推理任务 ---
echo "🚀 Inference task is starting in the background."
echo "--------------------------------------------------"
echo "Model: ${MODEL_ENV##*/}"
echo "Dataset: $DATASET ($MODE)"
echo "Log file will be written to: $LOG_FILE"
echo "--------------------------------------------------"

nohup python src/inference.py \
    --nl2sql_ckpt_path $MODEL_ENV \
    --dataset_name $DATASET \
    --input_file $INPUT_FILE \
    --output_file $OUTPUT_FILE \
    --database_path $DATABASE_PATH \
    --tensor_parallel_size $NUM_GPUS \
    --n $N \
    --temperature $TEMPERATURE \
    --output_format $OUTPUT_FORMAT \
    --table_value_cache_path $TABLE_VALUE_CACHE_PATH \
    --table_info_cache_path $TABLE_INFO_CACHE_PATH >> $LOG_FILE 2>&1 &

# --- 任务提交后给出提示信息 ---
echo "✅ Task submitted successfully!"
echo "Process ID (PID): $!"
echo "You can monitor the output in real-time with:"
echo "tail -f $LOG_FILE"
echo "You can now safely close this terminal."
