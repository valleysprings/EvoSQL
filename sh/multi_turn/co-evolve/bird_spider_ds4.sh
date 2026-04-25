#!/bin/bash
# Bird + Spider DS4 via OpenAI-compatible endpoint
# Usage:
#   bash sh/multi_turn/co-evolve/bird_spider_ds4.sh
#   DATASET=bird bash sh/multi_turn/co-evolve/bird_spider_ds4.sh
#   DATASET=spider-dev bash sh/multi_turn/co-evolve/bird_spider_ds4.sh
#   DATASET=spider-test bash sh/multi_turn/co-evolve/bird_spider_ds4.sh

set -euo pipefail

VERSION=${1:-${VERSION:-co-evolve}}
LIMIT=${LIMIT:-200}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}
MODEL_TAG=${MODEL_TAG:-ds4}
PYTHON_BIN_DEFAULT="/mnt/shared-storage-user/zhoujiawei/miniconda3/envs/sqlr2/bin/python"
PYTHON_BIN=${PYTHON_BIN:-}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    . "${REPO_ROOT}/.env"
    set +a
fi

OPENAI_MODEL_NAME=${OPENAI_MODEL_NAME:-${OPENAI_MODEL:-deepseek-v4-flash}}

if [ -z "${PYTHON_BIN}" ]; then
    if [ -x "${PYTHON_BIN_DEFAULT}" ]; then
        PYTHON_BIN="${PYTHON_BIN_DEFAULT}"
    else
        PYTHON_BIN="python"
    fi
fi

export LLM_BACKEND=openai
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

LOG_VERSION="${RUN_LABEL}"

if [ -n "${DATASET}" ]; then
    DATASETS=("${DATASET}")
else
    DATASETS=("bird" "spider-dev")
fi

echo "========================================================================"
echo "Bird + Spider DS4 via OpenAI endpoint"
echo "========================================================================"
echo "Datasets: ${DATASETS[*]}"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG} | Delay: ${DELAY}s"
echo "Model tag: ${MODEL_TAG} | OpenAI model: ${OPENAI_MODEL_NAME}"
echo "Device: CPU | Python: ${PYTHON_BIN}"
echo "========================================================================"

trap '' HUP

run_dataset() {
    local dataset=$1
    local split=dev
    local target_script

    case "${dataset}" in
        bird)
            target_script="${SCRIPT_DIR}/../standard/bird.sh"
            split=dev
            ;;
        spider-dev)
            target_script="${SCRIPT_DIR}/../standard/spider-dev.sh"
            split=dev
            ;;
        spider-test)
            target_script="${SCRIPT_DIR}/../standard/spider-test.sh"
            split=test
            ;;
        *)
            echo "Unknown dataset: ${dataset}" >&2
            exit 1
            ;;
    esac

    local log_dir="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${dataset}/${MODEL_TAG}"
    mkdir -p "${log_dir}"

    if [ "${DELAY}" -gt 0 ] 2>/dev/null; then
        (
            sleep "${DELAY}"
            cd "${REPO_ROOT}"
            TP_SIZE=1 \
            CHUNK_SIZE="${CHUNK_SIZE}" \
            VERSION="${VERSION}" \
            LIMIT="${LIMIT}" \
            RESUME="${RESUME}" \
            DEBUG="${DEBUG}" \
            PROMPT_STYLE="${PROMPT_STYLE}" \
            LLM_BACKEND=openai \
            PYTHONUNBUFFERED=1 \
            PYTHON_BIN="${PYTHON_BIN}" \
            bash "${target_script}" "${OPENAI_MODEL_NAME}" "${MODEL_TAG}"
        ) > "${log_dir}/shell.log" 2>&1 &
        echo "  CPU: ${MODEL_TAG} on ${dataset} (PID: $!) [delayed ${DELAY}s]"
    else
        (
            cd "${REPO_ROOT}"
            TP_SIZE=1 \
            CHUNK_SIZE="${CHUNK_SIZE}" \
            VERSION="${VERSION}" \
            LIMIT="${LIMIT}" \
            RESUME="${RESUME}" \
            DEBUG="${DEBUG}" \
            PROMPT_STYLE="${PROMPT_STYLE}" \
            LLM_BACKEND=openai \
            PYTHONUNBUFFERED=1 \
            PYTHON_BIN="${PYTHON_BIN}" \
            bash "${target_script}" "${OPENAI_MODEL_NAME}" "${MODEL_TAG}"
        ) > "${log_dir}/shell.log" 2>&1 &
        echo "  CPU: ${MODEL_TAG} on ${dataset} (PID: $!)"
    fi
}

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Starting ${dataset} DS4 experiment..."
    run_dataset "${dataset}"
    echo "Monitor: tail -f logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${dataset}/${MODEL_TAG}/shell.log"
    wait
    echo "${dataset} DS4 completed!"
done

echo ""
echo "All DS4 dataset runs completed!"
