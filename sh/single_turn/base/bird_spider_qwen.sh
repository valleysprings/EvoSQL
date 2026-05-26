#!/bin/bash
# ============================================================================
# Single-Turn: Bird + Spider 4-GPU sweep (4 jobs, 1 GPU each)
# ============================================================================
# Usage:
#   bash sh/single_turn/base/bird_spider_qwen.sh
#   DATASET=bird bash sh/single_turn/base/bird_spider_qwen.sh
#   DATASET=spider-dev bash sh/single_turn/base/bird_spider_qwen.sh
#   DATASET=spider-test bash sh/single_turn/base/bird_spider_qwen.sh
# ============================================================================
set -euo pipefail

LIMIT=${LIMIT:-200}
K=${K:-16}
CHUNK_SIZE=${CHUNK_SIZE:-400}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}
export TTS2_AUTO_RLAUNCH=${TTS2_AUTO_RLAUNCH:-0}
export LOCAL_DEBUG=${LOCAL_DEBUG:-0}
export LIMIT K TP_SIZE=1 CHUNK_SIZE DEBUG DELAY DATASET TTS2_AUTO_RLAUNCH LOCAL_DEBUG

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."
export GPU_LAUNCHER="${GPU_LAUNCHER:-$PWD/sh/4gpu_luancher.sh}"

if [ "${BAKA_RLAUNCH_JOB:-0}" = "1" ]; then
    mkdir -p "logs/single_turn/preflight"
    exec > >(tee -a "logs/single_turn/preflight/bird_spider_qwen_${HOSTNAME:-unknown}.log") 2>&1
    echo "[$(date '+%F %T')] entered rlaunch worker: $(hostname)"
    echo "PWD=$PWD"
    echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-}"
fi

source sh/single_turn/common_config.sh

export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "logs/single_turn/${LIMIT_PREFIX}"
LAUNCHER_LOG="logs/single_turn/${LIMIT_PREFIX}bird_spider_qwen_launcher.log"
if [ "${BAKA_RLAUNCH_JOB:-0}" != "1" ]; then
    exec > >(tee -a "$LAUNCHER_LOG") 2>&1
else
    echo "[$(date '+%F %T')] common_config loaded; LIMIT_PREFIX=${LIMIT_PREFIX}"
fi

if [ -n "$DATASET" ]; then
    DATASETS=("$DATASET")
else
    # DATASETS=("bird" "spider-dev" "spider-test")
    DATASETS=("bird")
    # DATASETS=("spider-dev" "spider-test")
fi

echo "========================================================================"
echo "Single-Turn: Bird + Spider 4-GPU sweep (4 jobs, 1 GPU each, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "DATASETS: ${DATASETS[*]}"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "DEBUG: ${DEBUG}"
echo "DELAY: ${DELAY}s"
echo "SINGLE_TURN_MODE: ${SINGLE_TURN_MODE}"
echo "SINGLE_TURN_ARGS: ${SINGLE_TURN_METHOD_ARGS}"
echo "SINGLE_TURN_TAG: ${SINGLE_TURN_LOG_SUFFIX:-<none>}"
echo "========================================================================"

trap '' HUP
CHILD_PIDS=()

# GPU_IDS=("0" "1" "2" "3")
GPU_IDS=("4" "5" "6" "7")
CASES=(
    "qwen25-coder-3b|models/qwen2.5-coder-3b|"
    "qwen25-coder-7b|models/qwen2.5-coder-7b|"
    "sql-r1-7b|models/sql-r1-7b|"
    "qwen3-4b|models/qwen3-4b|"
)

run_on_gpu() {
    local gpu=$1
    local name=$2
    local model_path=$3
    local enable_thinking=$4
    local dataset=$5
    local output_dir="eval_tmp/single_turn/${LIMIT_PREFIX}${dataset}/${name}"
    local log_dir="logs/single_turn/${LIMIT_PREFIX}${dataset}/${name}"
    if [ -n "${SINGLE_TURN_LOG_SUFFIX:-}" ]; then
        output_dir="${output_dir}/${SINGLE_TURN_LOG_SUFFIX}"
        log_dir="${log_dir}/${SINGLE_TURN_LOG_SUFFIX}"
    fi
    local log_file="${log_dir}/shell.log"

    mkdir -p "$output_dir" "$log_dir"

    read -r -a single_turn_method_argv <<< "${SINGLE_TURN_METHOD_ARGS}"
    local cmd=(
        python src/run.py
        "${single_turn_method_argv[@]}"
        --model "$model_path"
        --model-tag "$name"
        --dataset "$dataset"
        --output "$output_dir"
        --K "$K"
        --tp-size 1
        --chunk-size "$CHUNK_SIZE"
        --limit "$LIMIT"
    )

    if [ -n "${SINGLE_TURN_LOG_SUFFIX:-}" ]; then
        cmd+=(--log-suffix "${SINGLE_TURN_LOG_SUFFIX}")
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
        CHILD_PIDS+=("$!")
        echo "  GPU $gpu: $name on $dataset (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" > "$log_file" 2>&1 &
        CHILD_PIDS+=("$!")
        echo "  GPU $gpu: $name on $dataset (PID: $!)"
    fi
}

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Starting ${dataset} 4-GPU experiments (4 models, GPU 0-3)..."
    for i in "${!CASES[@]}"; do
        IFS='|' read -r name model_path enable_thinking <<< "${CASES[$i]}"
        run_on_gpu "${GPU_IDS[$i]}" "$name" "$model_path" "$enable_thinking" "$dataset"
    done

    echo ""
    echo "Monitor: tail -f logs/single_turn/${LIMIT_PREFIX}${dataset}/{qwen25-coder-3b,qwen25-coder-7b,sql-r1-7b,qwen3-4b}/shell.log"
    echo "Waiting for ${dataset} experiments to complete..."
    failed=0
    for pid in "${CHILD_PIDS[@]}"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done
    CHILD_PIDS=()
    if [ "$failed" -ne 0 ]; then
        echo "${dataset} sweep failed; inspect logs/single_turn/${LIMIT_PREFIX}${dataset}/*/shell.log" >&2
        exit 1
    fi
    echo "${dataset} 4-GPU sweep completed!"
done

echo ""
echo "All 4-GPU dataset sweeps completed!"
