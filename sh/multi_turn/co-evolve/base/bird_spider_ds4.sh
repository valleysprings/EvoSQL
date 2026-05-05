#!/bin/bash
# Bird + Spider DS4 via OpenAI-compatible endpoint
# Usage:
#   bash sh/multi_turn/co-evolve/base/bird_spider_ds4.sh
#   DATASET=bird bash sh/multi_turn/co-evolve/base/bird_spider_ds4.sh
#   DATASET=spider-dev bash sh/multi_turn/co-evolve/base/bird_spider_ds4.sh
#   DATASET=spider-test bash sh/multi_turn/co-evolve/base/bird_spider_ds4.sh

set -euo pipefail

VERSION=${1:-${VERSION:-co-evolve}}
LIMIT=${LIMIT:-200}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}
MODEL_TAG=${MODEL_TAG:-ds4}

export TTS2_AUTO_RLAUNCH=${TTS2_AUTO_RLAUNCH:-0}
export LOCAL_DEBUG=${LOCAL_DEBUG:-1}
export GPU_LAUNCHER_MODE=${GPU_LAUNCHER_MODE:-local}
export NO_RLAUNCH=${NO_RLAUNCH:-1}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
source "${SCRIPT_DIR}/../../common_config.sh"

if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    . "${REPO_ROOT}/.env"
    set +a
fi

OPENAI_MODEL_NAME=${OPENAI_MODEL_NAME:-${OPENAI_MODEL:-deepseek-v4-flash}}

export LLM_BACKEND=openai
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

LOG_VERSION="${RUN_LABEL}"

if [ -n "${DATASET}" ]; then
    DATASETS=("${DATASET}")
else
    DATASETS=("bird")
fi

echo "========================================================================"
echo "Bird + Spider DS4 via OpenAI endpoint"
echo "========================================================================"
echo "Datasets: ${DATASETS[*]}"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG} | Delay: ${DELAY}s"
echo "Model tag: ${MODEL_TAG} | OpenAI model: ${OPENAI_MODEL_NAME}"
echo "Device: CPU | Python: python"
echo "========================================================================"

trap '' HUP

run_dataset() {
    local dataset=$1
    local split=dev
    local target_script

    case "${dataset}" in
        bird)
            target_script="${SCRIPT_DIR}/../../standard/bird.sh"
            split=dev
            ;;
        spider-dev)
            target_script="${SCRIPT_DIR}/../../standard/spider-dev.sh"
            split=dev
            ;;
        spider-test)
            target_script="${SCRIPT_DIR}/../../standard/spider-test.sh"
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
            TTS2_AUTO_RLAUNCH="${TTS2_AUTO_RLAUNCH}" \
            LOCAL_DEBUG="${LOCAL_DEBUG}" \
            GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE}" \
            NO_RLAUNCH="${NO_RLAUNCH}" \
            WANDB_INFERENCE_LOG="${WANDB_INFERENCE_LOG}" \
            WANDB_MODE="${WANDB_MODE}" \
            WANDB_DISABLED="${WANDB_DISABLED}" \
            LLM_BACKEND=openai \
            PYTHONUNBUFFERED=1 \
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
            TTS2_AUTO_RLAUNCH="${TTS2_AUTO_RLAUNCH}" \
            LOCAL_DEBUG="${LOCAL_DEBUG}" \
            GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE}" \
            NO_RLAUNCH="${NO_RLAUNCH}" \
            WANDB_INFERENCE_LOG="${WANDB_INFERENCE_LOG}" \
            WANDB_MODE="${WANDB_MODE}" \
            WANDB_DISABLED="${WANDB_DISABLED}" \
            LLM_BACKEND=openai \
            PYTHONUNBUFFERED=1 \
            bash "${target_script}" "${OPENAI_MODEL_NAME}" "${MODEL_TAG}"
        ) > "${log_dir}/shell.log" 2>&1 &
        echo "  CPU: ${MODEL_TAG} on ${dataset} (PID: $!)"
    fi
}

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Starting ${dataset} DS4 experiment..."
    run_dataset "${dataset}"
    printf '%s\n' "Monitor: tail -f logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${dataset}/${MODEL_TAG}/shell.log"
    wait
    echo "${dataset} DS4 completed!"
done

echo ""
echo "All DS4 dataset runs completed!"
