#!/bin/bash
# Bird + Spider Qwen Family: run 8 qwen-family models on GPU 0-7
# Usage:
#   bash bird_spider_qwen.sh
#   DATASET=bird bash bird_spider_qwen.sh
#   DATASET=spider-dev bash bird_spider_qwen.sh
#   DATASET=spider-test bash bird_spider_qwen.sh

set -e

VERSION=${1:-${VERSION:-co-evolve}}
LIMIT=${LIMIT:-200}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../common_config.sh"

LOG_VERSION="${RUN_LABEL}"
export TP_SIZE=1

if [ -n "$DATASET" ]; then
    DATASETS=("$DATASET")
else
    # DATASETS=("bird" "spider-dev" "spider-test")
    DATASETS=("bird" "spider-dev")
fi

echo "========================================================================"
echo "Bird + Spider Qwen Family: Running 8 models on GPU 0-7 (Tp=1, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "Datasets: ${DATASETS[*]}"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG} | Delay: ${DELAY}s"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpu=$1
    local script=$2
    local log=$3
    local model_path=$4
    local model_name=$5
    local enable_thinking=$6
    local dataset=$7
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        (
            sleep "$DELAY" && \
            CUDA_VISIBLE_DEVICES=$gpu \
            TP_SIZE=1 \
            CHUNK_SIZE=$CHUNK_SIZE \
            VERSION=$VERSION \
            LIMIT=$LIMIT \
            RESUME=$RESUME \
            DEBUG=$DEBUG \
            PROMPT_STYLE=$PROMPT_STYLE \
            ENABLE_THINKING="$enable_thinking" \
            bash "$script" "$model_path" "$model_name"
        ) > "$log" 2>&1 &
        echo "  GPU $gpu: $model_name on $dataset (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu \
        TP_SIZE=1 \
        CHUNK_SIZE=$CHUNK_SIZE \
        VERSION=$VERSION \
        LIMIT=$LIMIT \
        RESUME=$RESUME \
        DEBUG=$DEBUG \
        PROMPT_STYLE=$PROMPT_STYLE \
        ENABLE_THINKING="$enable_thinking" \
        bash "$script" "$model_path" "$model_name" > "$log" 2>&1 &
        echo "  GPU $gpu: $model_name on $dataset (PID: $!)"
    fi
}

CASES=(
    "qwen3-4b-think|models/qwen3-4b|true"
    "qwen3-4b-nothink|models/qwen3-4b|false"
    "qwen3-8b-think|models/qwen3-8b|true"
    "qwen3-8b-nothink|models/qwen3-8b|false"
    "qwen2.5-coder-3b|models/qwen2.5-coder-3b|"
    "qwen2.5-coder-7b|models/qwen2.5-coder-7b|"
    "sql-r1-7b|models/sql-r1-7b|"
    "omni7b|models/omnisql-7b|"
)

GPU_IDS=("0" "1" "2" "3" "4" "5" "6" "7")

for dataset in "${DATASETS[@]}"; do
    if [ "$dataset" = "bird" ]; then
        target_script="${SCRIPT_DIR}/../../standard/bird.sh"
    else
        target_script="${SCRIPT_DIR}/../../standard/${dataset}.sh"
    fi

    echo ""
    echo "Starting ${dataset} qwen family experiments (8 models, GPU 0-7)..."

    for i in "${!CASES[@]}"; do
        IFS='|' read -r name model_path enable_thinking <<< "${CASES[$i]}"
        log_dir="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${dataset}/${name}"
        mkdir -p "$log_dir"
        run_on_gpu "${GPU_IDS[$i]}" "${target_script}" "${log_dir}/shell.log" "$model_path" "$name" "$enable_thinking" "$dataset"
    done

    echo ""
    echo "Monitor: tail -f logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${dataset}/*/shell.log"
    echo "Waiting for ${dataset} experiments to complete..."
    wait
    echo "${dataset} qwen family sweep completed!"
done

echo ""
echo "All dataset sweeps completed!"
