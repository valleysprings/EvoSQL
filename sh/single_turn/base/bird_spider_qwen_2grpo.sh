#!/bin/bash
# ============================================================================
# Single-Turn: Bird + Spider GRPO checkpoints (1 GPU per job)
#
# Default checkpoints:
#   - qwen3-4b-grpo: step 100
#   - qwen25-coder-3b-grpo: step 245 for bird, 100 for synsql
#
# Usage:
#   bash sh/single_turn/base/bird_spider_qwen_2grpo.sh
#   DATASET=bird bash sh/single_turn/base/bird_spider_qwen_2grpo.sh
#   DATASET=spider-dev bash sh/single_turn/base/bird_spider_qwen_2grpo.sh
#   DATASET=spider-test bash sh/single_turn/base/bird_spider_qwen_2grpo.sh
#   GPU_IDS=4,5 bash sh/single_turn/base/bird_spider_qwen_2grpo.sh
# ============================================================================
set -euo pipefail

LIMIT=${LIMIT:-200}
K=${K:-16}
CHUNK_SIZE=${CHUNK_SIZE:-400}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}
AUTO_MERGE=${AUTO_MERGE:-1}
GPU_IDS_CSV=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1}}
export TTS2_AUTO_RLAUNCH=${TTS2_AUTO_RLAUNCH:-0}
export LOCAL_DEBUG=${LOCAL_DEBUG:-0}
export LIMIT K TP_SIZE=1 CHUNK_SIZE DEBUG DELAY DATASET TTS2_AUTO_RLAUNCH LOCAL_DEBUG AUTO_MERGE

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."
export GPU_LAUNCHER="${GPU_LAUNCHER:-$PWD/sh/4gpu_luancher.sh}"

if [ "${BAKA_RLAUNCH_JOB:-0}" = "1" ]; then
    mkdir -p "logs/single_turn/preflight"
    exec > >(tee -a "logs/single_turn/preflight/bird_spider_qwen_2grpo_${HOSTNAME:-unknown}.log") 2>&1
    echo "[$(date '+%F %T')] entered rlaunch worker: $(hostname)"
    echo "PWD=$PWD"
    echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-}"
fi

source sh/single_turn/common_config.sh

export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "logs/single_turn/${LIMIT_PREFIX}"
LAUNCHER_LOG="logs/single_turn/${LIMIT_PREFIX}bird_spider_qwen_2grpo_launcher.log"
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

IFS=',' read -r -a GPU_IDS_ARRAY <<< "$GPU_IDS_CSV"
if [ "${#GPU_IDS_ARRAY[@]}" -lt 1 ]; then
    echo "GPU_IDS must contain at least 1 GPU, e.g. GPU_IDS=0" >&2
    exit 1
fi

echo "========================================================================"
echo "Single-Turn: GRPO checkpoints (1 GPU per job, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "DATASETS: ${DATASETS[*]}"
echo "GPU_IDS: ${GPU_IDS_ARRAY[*]}"
echo "LIMIT: ${LIMIT} (0 = full dataset)"
echo "LIMIT_PREFIX: ${LIMIT_PREFIX}"
echo "DEBUG: ${DEBUG}"
echo "DELAY: ${DELAY}s"
echo "SINGLE_TURN_MODE: ${SINGLE_TURN_MODE}"
echo "SINGLE_TURN_ARGS: ${SINGLE_TURN_METHOD_ARGS}"
echo "SINGLE_TURN_TAG: ${SINGLE_TURN_LOG_SUFFIX:-<none>}"
echo "AUTO_MERGE: ${AUTO_MERGE}"
echo "========================================================================"

trap '' HUP
CHILD_PIDS=()

QWEN3_GRPO_STEP=${QWEN3_GRPO_STEP:-100}
QWEN25_GRPO_STEP=${QWEN25_GRPO_STEP:-100}
GRPO_TRAIN_DATASET=${GRPO_TRAIN_DATASET:-synsql}
GRPO_CHECKPOINT_ROOT=${GRPO_CHECKPOINT_ROOT:-checkpoints/training/grpo/full/${GRPO_TRAIN_DATASET}}

if [ "$GRPO_TRAIN_DATASET" = "synsql" ]; then
    CASES=(
        "qwen3-4b-grpo|${GRPO_CHECKPOINT_ROOT}/4GPU-qwen3-4b-GRPO-Gen-Start0-synsql|${QWEN3_GRPO_STEP}|false"
        "qwen25-coder-3b-grpo|${GRPO_CHECKPOINT_ROOT}/4GPU-qwen2.5-coder-3b-GRPO-BASE-synsql|${QWEN25_GRPO_STEP}|"
    )
else
    CASES=(
        "qwen3-4b-grpo|${GRPO_CHECKPOINT_ROOT}/4GPU-qwen3-4b-GRPO-Gen-Start0-${GRPO_TRAIN_DATASET}|${QWEN3_GRPO_STEP}|false"
        "qwen25-coder-3b-grpo|${GRPO_CHECKPOINT_ROOT}/4GPU-qwen2.5-coder-3b-GRPO-BASE-${GRPO_TRAIN_DATASET}|${QWEN25_GRPO_STEP}|"
    )
fi

has_hf_weights() {
    local model_dir="$1"
    compgen -G "${model_dir}/*.safetensors" >/dev/null && return 0
    compgen -G "${model_dir}/*.bin" >/dev/null && return 0
    [ -f "${model_dir}/model.safetensors.index.json" ] && return 0
    [ -f "${model_dir}/pytorch_model.bin.index.json" ] && return 0
    return 1
}

resolve_checkpoint_dirs() {
    local checkpoint_root="$1"
    local step="$2"
    local marker_dir step_dir actor_dir merged_dir

    if [ -z "$step" ]; then
        echo "Empty checkpoint step for ${checkpoint_root}" >&2
        return 1
    fi

    marker_dir="$(cd "$checkpoint_root" && pwd)"
    step_dir="${marker_dir}/global_step_${step}"
    actor_dir="${step_dir}/actor"
    merged_dir="${step_dir}_merged"
    echo "${step}|${actor_dir}|${merged_dir}"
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
    if [ "${EVAL_ONLY:-0}" = "1" ]; then
        cmd+=(--eval-only)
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

RESOLVED_CASES=()
for case_entry in "${CASES[@]}"; do
    IFS='|' read -r name checkpoint_root step enable_thinking <<< "$case_entry"
    IFS='|' read -r step actor_dir merged_dir <<< "$(resolve_checkpoint_dirs "$checkpoint_root" "$step")"
    model_tag="${name}-s${step}"
    model_path="$(prepare_model "$model_tag" "$actor_dir" "$merged_dir")"
    RESOLVED_CASES+=("${model_tag}|${model_path}|${enable_thinking}")
done
if [ "${#GPU_IDS_ARRAY[@]}" -lt "${#RESOLVED_CASES[@]}" ]; then
    echo "GPU_IDS must contain at least ${#RESOLVED_CASES[@]} GPU(s) for the enabled GRPO cases." >&2
    exit 1
fi

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Starting ${dataset} GRPO experiments (${#RESOLVED_CASES[@]} checkpoint(s), GPU_IDS=${GPU_IDS_ARRAY[*]})..."
    for i in "${!RESOLVED_CASES[@]}"; do
        IFS='|' read -r name model_path enable_thinking <<< "${RESOLVED_CASES[$i]}"
        run_on_gpu "${GPU_IDS_ARRAY[$i]}" "$name" "$model_path" "$enable_thinking" "$dataset"
    done

    echo ""
    echo "Monitor: tail -f logs/single_turn/${LIMIT_PREFIX}${dataset}/{qwen25-coder-3b-grpo-*,qwen3-4b-grpo-*}/shell.log"
    echo "Waiting for ${dataset} experiments to complete..."
    failed=0
    for pid in "${CHILD_PIDS[@]}"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done
    CHILD_PIDS=()
    if [ "$failed" -ne 0 ]; then
        echo "${dataset} latest GRPO sweep failed; inspect logs/single_turn/${LIMIT_PREFIX}${dataset}/*/shell.log" >&2
        exit 1
    fi
    echo "${dataset} latest GRPO sweep completed!"
done

echo ""
echo "All latest GRPO dataset sweeps completed!"
