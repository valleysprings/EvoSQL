#!/bin/bash
# ============================================================================
# Single-Turn: Bird + Spider DS4 via OpenAI-compatible endpoint
# ============================================================================
# Usage:
#   bash sh/single_turn/base/bird_spider_ds4.sh
#   DATASET=bird bash sh/single_turn/base/bird_spider_ds4.sh
#   DATASET=spider-dev bash sh/single_turn/base/bird_spider_ds4.sh
#   DATASET=spider-test bash sh/single_turn/base/bird_spider_ds4.sh
# ============================================================================
set -euo pipefail

LIMIT=${LIMIT:-200}
K=${K:-8}
CHUNK_SIZE=${CHUNK_SIZE:-200}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}
MODEL_TAG=${MODEL_TAG:-ds4}
export LIMIT K TP_SIZE=1 CHUNK_SIZE DEBUG DELAY DATASET

if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
    export LIMIT_PREFIX="limit${LIMIT}/"
else
    export LIMIT_PREFIX="full/"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

if [ -f ".env" ]; then
    set -a
    . ./.env
    set +a
fi

OPENAI_MODEL_NAME=${OPENAI_MODEL_NAME:-${OPENAI_MODEL:-deepseek-v4-flash}}

export LLM_BACKEND=openai
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
source sh/single_turn/common_config.sh

if [ -n "$DATASET" ]; then
    DATASETS=("$DATASET")
else
    # DATASETS=("bird" "spider-dev" "spider-test")
    DATASETS=("bird" "spider-dev")
fi

echo "========================================================================"
echo "Single-Turn: Bird + Spider DS4 via OpenAI endpoint"
echo "========================================================================"
echo "DATASETS: ${DATASETS[*]}"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "DEBUG: ${DEBUG}"
echo "DELAY: ${DELAY}s"
echo "SINGLE_TURN_MODE: ${SINGLE_TURN_MODE}"
echo "SINGLE_TURN_ARGS: ${SINGLE_TURN_METHOD_ARGS}"
echo "SINGLE_TURN_TAG: ${SINGLE_TURN_LOG_SUFFIX:-<none>}"
echo "Model tag: ${MODEL_TAG} | OpenAI model: ${OPENAI_MODEL_NAME}"
echo "Device: CPU | Python: python"
echo "========================================================================"

trap '' HUP

run_dataset() {
    local dataset=$1
    local output_dir="eval_tmp/single_turn/${LIMIT_PREFIX}${dataset}/${MODEL_TAG}"
    local log_dir="logs/single_turn/${LIMIT_PREFIX}${dataset}/${MODEL_TAG}"
    if [ -n "${SINGLE_TURN_LOG_SUFFIX:-}" ]; then
        output_dir="${output_dir}/${SINGLE_TURN_LOG_SUFFIX}"
        log_dir="${log_dir}/${SINGLE_TURN_LOG_SUFFIX}"
    fi
    local log_file="${log_dir}/shell.log"

    mkdir -p "${output_dir}" "${log_dir}"

    read -r -a single_turn_method_argv <<< "${SINGLE_TURN_METHOD_ARGS}"
    local cmd=(
        python src/run.py
        "${single_turn_method_argv[@]}"
        --model "${OPENAI_MODEL_NAME}"
        --model-tag "${MODEL_TAG}"
        --dataset "${dataset}"
        --output "${output_dir}"
        --K "${K}"
        --tp-size 1
        --chunk-size "${CHUNK_SIZE}"
        --limit "${LIMIT}"
    )

    if [ -n "${SINGLE_TURN_LOG_SUFFIX:-}" ]; then
        cmd+=(--log-suffix "${SINGLE_TURN_LOG_SUFFIX}")
    fi
    if [ "${DEBUG}" = "1" ]; then
        cmd+=(--debug)
    fi

    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        (
            sleep "$DELAY"
            "${cmd[@]}"
        ) > "${log_file}" 2>&1 &
        echo "  CPU: ${MODEL_TAG} on ${dataset} (PID: $!) [delayed ${DELAY}s]"
    else
        "${cmd[@]}" > "${log_file}" 2>&1 &
        echo "  CPU: ${MODEL_TAG} on ${dataset} (PID: $!)"
    fi
}

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Starting ${dataset} DS4 experiment..."
    run_dataset "${dataset}"
    echo "Monitor: tail -f logs/single_turn/${LIMIT_PREFIX}${dataset}/${MODEL_TAG}/shell.log"
    wait
    echo "${dataset} DS4 completed!"
done

echo ""
echo "All DS4 dataset runs completed!"
