#!/bin/bash
# ============================================================================
# Single-Turn: Bird qwen3 SDPO step100/200 deduction/induction
#
# Checkpoints:
#   - full/bird/{stage1_deduction,stage2_induction}/qwen3-4b-nothink
#   - global_step_100 and global_step_200
#
# Usage:
#   bash sh/single_turn/base/bird_spider_qwen_4sdpo.sh
#   DATASET=bird bash sh/single_turn/base/bird_spider_qwen_4sdpo.sh
#   DATASET=spider-dev bash sh/single_turn/base/bird_spider_qwen_4sdpo.sh
#   DATASET=spider-test bash sh/single_turn/base/bird_spider_qwen_4sdpo.sh
# ============================================================================
set -euo pipefail

LIMIT=${LIMIT:-200}
K=${K:-16}
CHUNK_SIZE=${CHUNK_SIZE:-400}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}
SDPO_STEPS=${SDPO_STEPS:-${SDPO_STEP:-"100 200"}}
AUTO_MERGE=${AUTO_MERGE:-1}
export TTS2_AUTO_RLAUNCH=${TTS2_AUTO_RLAUNCH:-0}
export LOCAL_DEBUG=${LOCAL_DEBUG:-0}
export LIMIT K TP_SIZE=1 CHUNK_SIZE DEBUG DELAY DATASET SDPO_STEPS TTS2_AUTO_RLAUNCH LOCAL_DEBUG AUTO_MERGE

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."
export GPU_LAUNCHER="${GPU_LAUNCHER:-$PWD/sh/8gpu_luancher.sh}"

if [ "${BAKA_RLAUNCH_JOB:-0}" = "1" ]; then
    mkdir -p "logs/single_turn/preflight"
    exec > >(tee -a "logs/single_turn/preflight/bird_spider_qwen_4sdpo_${HOSTNAME:-unknown}.log") 2>&1
    echo "[$(date '+%F %T')] entered rlaunch worker: $(hostname)"
    echo "PWD=$PWD"
    echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-}"
fi

source sh/single_turn/common_config.sh

export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "logs/single_turn/${LIMIT_PREFIX}"
LAUNCHER_LOG="logs/single_turn/${LIMIT_PREFIX}bird_spider_qwen_4sdpo_launcher.log"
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
fi

echo "========================================================================"
echo "Single-Turn: qwen3 SDPO steps [${SDPO_STEPS}] bird deduction/induction checkpoints (8 slots, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "DATASETS: ${DATASETS[*]}"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "SDPO_STEPS: ${SDPO_STEPS}"
echo "DEBUG: ${DEBUG}"
echo "DELAY: ${DELAY}s"
echo "SINGLE_TURN_MODE: ${SINGLE_TURN_MODE}"
echo "SINGLE_TURN_ARGS: ${SINGLE_TURN_METHOD_ARGS}"
echo "SINGLE_TURN_TAG: ${SINGLE_TURN_LOG_SUFFIX:-<none>}"
echo "AUTO_MERGE: ${AUTO_MERGE}"
echo "========================================================================"

trap '' HUP
CHILD_PIDS=()

GPU_IDS=("0" "1" "2" "3" "4" "5" "6" "7")
MAX_PARALLEL=${MAX_PARALLEL:-${#GPU_IDS[@]}}
read -r -a SDPO_STEP_LIST <<< "$SDPO_STEPS"
CASES=()
for step in "${SDPO_STEP_LIST[@]}"; do
    CASES+=(
        "qwen3-4b-nothink-sdpo-bird-deduction-s${step}|checkpoints/training/sdpo/full/bird/stage1_deduction/qwen3-4b-nothink/global_step_${step}/actor|checkpoints/training/sdpo/full/bird/stage1_deduction/qwen3-4b-nothink/global_step_${step}_merged|false"
        "qwen3-4b-nothink-sdpo-bird-induction-s${step}|checkpoints/training/sdpo/full/bird/stage2_induction/qwen3-4b-nothink/global_step_${step}/actor|checkpoints/training/sdpo/full/bird/stage2_induction/qwen3-4b-nothink/global_step_${step}_merged|false"
    )
done

if [ "$MAX_PARALLEL" -gt "${#GPU_IDS[@]}" ] 2>/dev/null; then
    echo "MAX_PARALLEL=${MAX_PARALLEL} exceeds available GPU_IDS (${#GPU_IDS[@]})" >&2
    exit 1
fi

has_hf_weights() {
    local model_dir="$1"
    compgen -G "${model_dir}/*.safetensors" >/dev/null && return 0
    compgen -G "${model_dir}/*.bin" >/dev/null && return 0
    [ -f "${model_dir}/model.safetensors.index.json" ] && return 0
    [ -f "${model_dir}/pytorch_model.bin.index.json" ] && return 0
    return 1
}

prepare_model() {
    local name="$1"
    local actor_dir="$2"
    local merged_dir="$3"

    if [ -f "${merged_dir}/config.json" ] && has_hf_weights "$merged_dir"; then
        echo "$merged_dir"
        return 0
    fi

    if [ ! -f "${actor_dir}/fsdp_config.json" ]; then
        echo "No FSDP actor checkpoint found for ${name}: ${actor_dir}" >&2
        return 1
    fi

    if [ "$AUTO_MERGE" != "1" ]; then
        echo "Merged full model missing for ${name}: ${merged_dir}" >&2
        echo "Run: python -m verl.model_merger merge --backend fsdp --local_dir ${actor_dir} --target_dir ${merged_dir}" >&2
        return 1
    fi

    echo "Merging ${name}: ${actor_dir} -> ${merged_dir}" >&2
    python -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "$actor_dir" \
        --target_dir "$merged_dir" >&2

    if [ ! -f "${merged_dir}/config.json" ] || ! has_hf_weights "$merged_dir"; then
        echo "Merged full model is still missing HF weights for ${name}: ${merged_dir}" >&2
        return 1
    fi

    echo "$merged_dir"
}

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

wait_for_batch() {
    local label="$1"
    local failed=0
    local pid

    if [ "${#CHILD_PIDS[@]}" -eq 0 ]; then
        return 0
    fi

    echo ""
    echo "Waiting for ${label} (${#CHILD_PIDS[@]} jobs) to complete..."
    failed=0
    for pid in "${CHILD_PIDS[@]}"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done
    CHILD_PIDS=()
    if [ "$failed" -ne 0 ]; then
        echo "${label} failed; inspect logs/single_turn/${LIMIT_PREFIX}*/*/shell.log" >&2
        exit 1
    fi
    echo "${label} completed."
}

echo ""
echo "Starting ${#DATASETS[@]} dataset(s) x ${#CASES[@]} checkpoint(s), max ${MAX_PARALLEL} concurrent jobs on GPU ${GPU_IDS[*]}..."
for dataset in "${DATASETS[@]}"; do
    echo "Monitor ${dataset}: tail -f logs/single_turn/${LIMIT_PREFIX}${dataset}/*/shell.log"
done

batch_index=1
batch_count=0
total_count=0
for dataset in "${DATASETS[@]}"; do
    for i in "${!CASES[@]}"; do
        IFS='|' read -r name actor_dir merged_dir enable_thinking <<< "${CASES[$i]}"
        slot=$((batch_count % MAX_PARALLEL))
        model_path="$(prepare_model "$name" "$actor_dir" "$merged_dir")"
        run_on_gpu "${GPU_IDS[$slot]}" "$name" "$model_path" "$enable_thinking" "$dataset"
        batch_count=$((batch_count + 1))
        total_count=$((total_count + 1))

        if [ "$batch_count" -eq "$MAX_PARALLEL" ]; then
            wait_for_batch "batch ${batch_index}"
            batch_index=$((batch_index + 1))
            batch_count=0
        fi
    done
done

wait_for_batch "batch ${batch_index}"

echo ""
echo "All qwen3 SDPO steps [${SDPO_STEPS}] deduction/induction sweeps completed (${total_count} jobs)!"
