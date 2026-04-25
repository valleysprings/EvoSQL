#!/bin/bash
# ============================================================================
# Single-Turn: Single Dataset Qwen Family Sweep (8 jobs, 1 GPU each)
# ============================================================================
# Usage:
#   bash sh/single_turn/origin/bird_spider_qwen.sh
#   DATASET=bird bash sh/single_turn/origin/bird_spider_qwen.sh
#   DATASET=spider-dev bash sh/single_turn/origin/bird_spider_qwen.sh
#   DATASET=spider-test bash sh/single_turn/origin/bird_spider_qwen.sh
# ============================================================================
set -euo pipefail

LIMIT=${LIMIT:-200}
K=${K:-16}
CHUNK_SIZE=${CHUNK_SIZE:-200}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}
export LIMIT K TP_SIZE=1 CHUNK_SIZE DEBUG DELAY DATASET

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

source sh/single_turn/common_config.sh

export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

if [ -n "$DATASET" ]; then
    DATASETS=("$DATASET")
else
    DATASETS=("bird" "spider-dev" "spider-test")
fi

echo "========================================================================"
echo "Single-Turn: Bird + Spider Qwen Family Sweep (8 jobs, 1 GPU each, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "DATASETS: ${DATASETS[*]}"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "DEBUG: ${DEBUG}"
echo "DELAY: ${DELAY}s"
echo "========================================================================"

trap '' HUP

GPU_IDS=("0" "1" "2" "3" "4" "5" "6" "7")
CASES=(
    "qwen3-4b-think|models/qwen3-4b|true"
    "qwen3-4b-nothink|models/qwen3-4b|false"
    "qwen3-8b-think|models/qwen3-8b|true"
    "qwen3-8b-nothink|models/qwen3-8b|false"
    "qwen25-coder-3b|models/qwen2.5-coder-3b|"
    "qwen25-coder-7b|models/qwen2.5-coder-7b|"
    "sql-r1-7b|models/sql-r1-7b|"
    "omni7b|models/omnisql-7b|"
)

run_on_gpu() {
    local gpu=$1
    local name=$2
    local model_path=$3
    local enable_thinking=$4
    local dataset=$5
    local output_dir="eval_tmp/single_turn/${LIMIT_PREFIX}${dataset}/${name}"
    local log_dir="logs/single_turn/${LIMIT_PREFIX}${dataset}/${name}"
    local log_file="${log_dir}/shell.log"

    mkdir -p "$output_dir" "$log_dir"

    local cmd=(
        python src/run.py
        --method single
        --model "$model_path"
        --dataset "$dataset"
        --output "$output_dir"
        --K "$K"
        --tp-size 1
        --chunk-size "$CHUNK_SIZE"
        --limit "$LIMIT"
    )

    if [ -n "${LOG_SUFFIX:-}" ]; then
        cmd+=(--log-suffix "${LOG_SUFFIX}")
    fi
    if [ -n "$enable_thinking" ]; then
        cmd+=(--enable-thinking "$enable_thinking")
    fi
    if [ "${DEBUG}" = "1" ]; then
        cmd+=(--debug)
    fi

    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        (
            sleep "$DELAY"
            CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}"
        ) > "$log_file" 2>&1 &
        echo "  GPU $gpu: $name on $dataset (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" > "$log_file" 2>&1 &
        echo "  GPU $gpu: $name on $dataset (PID: $!)"
    fi
}

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Starting ${dataset} qwen family experiments (8 models, GPU 0-7)..."
    for i in "${!CASES[@]}"; do
        IFS='|' read -r name model_path enable_thinking <<< "${CASES[$i]}"
        run_on_gpu "${GPU_IDS[$i]}" "$name" "$model_path" "$enable_thinking" "$dataset"
    done

    echo ""
    echo "Monitor: tail -f logs/single_turn/${LIMIT_PREFIX}${dataset}/*/shell.log"
    echo "Waiting for ${dataset} experiments to complete..."
    wait
    echo "${dataset} qwen family sweep completed!"
done

echo ""
echo "All dataset sweeps completed!"
