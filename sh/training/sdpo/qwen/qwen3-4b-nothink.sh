#!/bin/bash
# qwen3-4b-nothink: 4 independent settings in parallel on 8 GPUs
# GPU 0,1: lora stage1
# GPU 2,3: lora stage2 from base model
# GPU 4,5: full stage1
# GPU 6,7: full stage2 from base model
set -euo pipefail

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export BAKA_CONDA_ENV="${BAKA_CONDA_ENV:-sqlr2}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SDPO_DIR}/common_config.sh"

MODEL_SELECTOR="qwen3-4b-nothink"
DATASET="${DATASET:-bird}"

echo "========================================================================"
echo "qwen3-4b-nothink | parallel 4 independent settings | 2 GPUs/job"
echo "  GPU 0,1: lora stage1"
echo "  GPU 2,3: lora stage2 from base model"
echo "  GPU 4,5: full stage1"
echo "  GPU 6,7: full stage2 from base model"
echo "  throughput profile is selected from src/config/model_training.yaml"
echo "========================================================================"

pids=()
labels=()
logs=()

run_setting() {
  local gpus="$1" flavor="$2" stage_script="$3" label="$4"
  local log_dir="${PROJECT_ROOT}/logs/training/sdpo/launcher/${DATASET}/${MODEL_SELECTOR}"
  local log_file="${log_dir}/${flavor}_${label}.log"
  local env_args=(
    CUDA_VISIBLE_DEVICES="$gpus"
    NUM_GPUS_PER_NODE=2
    GPU_ENV="2GPU"
    MODEL_SELECTOR="$MODEL_SELECTOR"
    DATASET="$DATASET"
    SDPO_TRAINING_FLAVOR="$flavor"
  )
  if [ "$label" = "stage2" ]; then
    env_args+=(STAGE2_INIT_MODE=base)
  fi
  mkdir -p "$log_dir"
  echo "[${flavor} ${label}] GPUs ${gpus} starting... log=${log_file}"
  env "${env_args[@]}" bash "$stage_script" \
  > "$log_file" 2>&1 &

  pids+=("$!")
  labels+=("${flavor} ${label}")
  logs+=("$log_file")
  echo "[${flavor} ${label}] PID=$!"
}

wait_for_jobs() {
  local status=0
  local i
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      status=1
      echo "[${labels[$i]}] FAILED: ${logs[$i]}" >&2
    else
      echo "[${labels[$i]}] Done."
    fi
  done
  return "$status"
}

run_setting "0,1" lora "${SDPO_DIR}/standard/stage1.sh" "stage1"
run_setting "2,3" lora "${SDPO_DIR}/standard/stage2.sh" "stage2"
run_setting "4,5" full "${SDPO_DIR}/standard/stage1.sh" "stage1"
run_setting "6,7" full "${SDPO_DIR}/standard/stage2.sh" "stage2"

echo ""
echo "Waiting for all 4 qwen3-4b-nothink runs to complete..."
wait_for_jobs
echo "qwen3-4b-nothink all 4 settings completed!"
