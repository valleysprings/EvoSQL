#!/bin/bash
# Continual: stage2 for both models × both variants (lora+full)
# Uses latest stage1 checkpoint as starting point
# GPU 0,1: qwen2.5-coder-3b lora stage2
# GPU 2,3: qwen2.5-coder-3b full stage2
# GPU 4,5: qwen3-4b-nothink lora stage2
# GPU 6,7: qwen3-4b-nothink full stage2
set -euo pipefail

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export BAKA_CONDA_ENV="${BAKA_CONDA_ENV:-sqlr2}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SDPO_DIR}/common_config.sh"

DATASET="${DATASET:-bird}"

echo "========================================================================"
echo "Continual stage2 | 2 models × 2 variants × 2 GPUs = 8 GPUs"
echo "  GPU 0,1: qwen2.5-coder-3b lora stage2"
echo "  GPU 2,3: qwen2.5-coder-3b full stage2"
echo "  GPU 4,5: qwen3-4b-nothink lora stage2"
echo "  GPU 6,7: qwen3-4b-nothink full stage2"
echo "  throughput profile is selected from src/config/model_training.yaml"
echo "========================================================================"

pids=()
labels=()
logs=()

run_stage2() {
  local gpus="$1" model="$2" flavor="$3"
  local log_dir="${PROJECT_ROOT}/logs/training/sdpo/launcher/${DATASET}/continual_stage2"
  local log_file="${log_dir}/${model}_${flavor}_stage2.log"
  mkdir -p "$log_dir"
  echo "  GPUs ${gpus}: ${model} ${flavor} stage2 | log=${log_file}"
  CUDA_VISIBLE_DEVICES="$gpus" \
  NUM_GPUS_PER_NODE=2 GPU_ENV="2GPU" \
  MODEL_SELECTOR="$model" DATASET="$DATASET" SDPO_TRAINING_FLAVOR="$flavor" \
  bash "${SDPO_DIR}/standard/stage2.sh" \
  > "$log_file" 2>&1 &

  pids+=("$!")
  labels+=("${model} ${flavor} stage2")
  logs+=("$log_file")
  echo "  PID=$!"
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

run_stage2 "0,1" "qwen2.5-coder-3b" "lora"
run_stage2 "2,3" "qwen2.5-coder-3b" "full"
run_stage2 "4,5" "qwen3-4b-nothink" "lora"
run_stage2 "6,7" "qwen3-4b-nothink" "full"

echo ""
echo "Waiting for all 4 stage2 runs to complete..."
wait_for_jobs
echo "All continual stage2 runs completed!"
