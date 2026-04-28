#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SDPO_DIR}/common_config.sh"

QWEN_DEFAULT_MODELS=(
  "qwen2.5-coder-3b"
  "qwen2.5-coder-7b"
  "qwen3-4b-nothink"
  "qwen3-8b-nothink"
)

if [ -z "${MODELS:-}" ] && [ -z "${MODEL_SELECTOR:-${MODEL_ENV:-}}" ]; then
  MODELS="$(IFS=,; echo "${QWEN_DEFAULT_MODELS[*]}")"
fi

ensure_training_runtime
ensure_seed_dataset

mapfile -t REQUESTED_MODELS < <(get_requested_model_selectors)
if should_launch_parallel_top_level "${#REQUESTED_MODELS[@]}"; then
  launch_parallel_model_jobs "${SDPO_DIR}/standard/two_stage.sh" "two_stage" "$@"
  exit $?
fi

if [ "${#REQUESTED_MODELS[@]}" -ne 1 ]; then
  echo "qwen/two_stage.sh expects either a single MODEL_SELECTOR or the default qwen multi-model launch." >&2
  exit 1
fi

MODEL_SELECTOR="${REQUESTED_MODELS[0]}" \
DATASET="${DATASET:-$DEFAULT_DATASET}" \
bash "${SDPO_DIR}/standard/two_stage.sh" "$@"
