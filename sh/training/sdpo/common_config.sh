#!/bin/bash

SDPO_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SDPO_COMMON_DIR}/../../.." && pwd)"
TRAINING_CONFIG_PATH="${PROJECT_ROOT}/src/config/training.yaml"
DEFAULT_CONFIG_PYTHON="/mnt/shared-storage-user/zhoujiawei/miniconda3/envs/sdpo/bin/python"
CONFIG_PYTHON_BIN="${CONFIG_PYTHON_BIN:-$DEFAULT_CONFIG_PYTHON}"

if [ ! -x "$CONFIG_PYTHON_BIN" ]; then
  CONFIG_PYTHON_BIN="${CONFIG_PYTHON_BIN_FALLBACK:-python3}"
fi

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VLLM_USE_FLASHINFER="${VLLM_USE_FLASHINFER:-0}"

sanitize_pytorch_cuda_alloc_conf() {
  local raw="${PYTORCH_CUDA_ALLOC_CONF:-}"
  local sanitized=""
  local entry

  IFS=',' read -ra entries <<< "$raw"
  for entry in "${entries[@]}"; do
    entry="${entry#"${entry%%[![:space:]]*}"}"
    entry="${entry%"${entry##*[![:space:]]}"}"

    case "$entry" in
      expandable_segments:True|expandable_segments:true)
        continue
        ;;
    esac

    if [ -n "$entry" ]; then
      if [ -n "$sanitized" ]; then
        sanitized="${sanitized},"
      fi
      sanitized="${sanitized}${entry}"
    fi
  done

  if [ -n "$sanitized" ]; then
    export PYTORCH_CUDA_ALLOC_CONF="$sanitized"
  else
    unset PYTORCH_CUDA_ALLOC_CONF
  fi
}

sanitize_pytorch_cuda_alloc_conf

SUPPORTED_MODEL_SELECTORS=(
  "qwen2.5-coder-3b"
  "qwen2.5-coder-7b"
  "qwen3-4b-think"
  "qwen3-4b-nothink"
  "qwen3-8b-think"
  "qwen3-8b-nothink"
)

DEFAULT_MODEL_SELECTORS=(
  "qwen2.5-coder-3b"
  "qwen2.5-coder-7b"
  "qwen3-4b-nothink"
  "qwen3-8b-nothink"
)

print_supported_models() {
  printf '%s\n' "${SUPPORTED_MODEL_SELECTORS[@]}"
}

yaml_exports() {
  "$CONFIG_PYTHON_BIN" - "$TRAINING_CONFIG_PATH" <<'PY'
import shlex
import sys
import yaml

config_path = sys.argv[1]
with open(config_path, "r", encoding="utf-8") as f:
    root = yaml.safe_load(f) or {}

cfg = root.get("sdpo", {})

def get(path, default=None):
    cur = cfg
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur

def norm(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)

pairs = {
    "PYTHON_BIN": get("runtime.python_bin"),
    "PROJECT_NAME": get("runtime.project_name"),
    "NNODES": get("runtime.nnodes"),
    "NUM_GPUS_PER_NODE": get("runtime.num_gpus_per_node"),
    "GPU_ENV": get("runtime.gpu_env"),
    "RUN_ASYNC": get("runtime.run_async"),
    "DELAY": get("runtime.delay"),
    "PARALLEL_ENABLED": get("runtime.parallel_enabled"),
    "PARALLEL_GPU_GROUPS": get("runtime.parallel_gpu_groups"),
    "DEFAULT_DATASET": get("dataset.default"),
    "SEED_DATASET_SAMPLE_SIZE": get("dataset.build.sample_size"),
    "SEED_DATASET_VAL_RATIO": get("dataset.build.val_ratio"),
    "SEED_DATASET_SEED": get("dataset.build.seed"),
    "SEED": get("trainer.seed"),
    "TOTAL_EPOCHS": get("trainer.total_epochs"),
    "SAVE_FREQ": get("trainer.save_freq"),
    "TEST_FREQ": get("trainer.test_freq"),
    "VAL_BEFORE_TRAIN": get("trainer.val_before_train"),
    "DATALOADER_NUM_WORKERS": get("trainer.dataloader_num_workers"),
    "REWARD_MANAGER_NUM_PROCESSES": get("trainer.reward_manager_num_processes"),
    "TRAIN_BATCH_SIZE": get("data.train_batch_size"),
    "VAL_BATCH_SIZE": get("data.val_batch_size"),
    "MAX_PROMPT_LENGTH": get("data.max_prompt_length"),
    "MAX_RESPONSE_LENGTH": get("data.max_response_length"),
    "ENABLE_ACTIVATION_OFFLOAD": get("model.enable_activation_offload"),
    "ROLLOUT_PROMPT_LENGTH": get("rollout.prompt_length"),
    "ROLLOUT_RESPONSE_LENGTH": get("rollout.response_length"),
    "ADV_ESTIMATOR": get("algorithm.adv_estimator"),
    "NORM_ADV_BY_STD_IN_GRPO": get("algorithm.norm_adv_by_std_in_grpo"),
    "ROLLOUT_IS_MODE": get("algorithm.rollout_is_mode"),
    "ROLLOUT_IS_THRESHOLD": get("algorithm.rollout_is_threshold"),
    "USE_DYNAMIC_BSZ": get("actor.use_dynamic_bsz"),
    "PPO_MINI_BATCH_SIZE": get("actor.ppo_mini_batch_size"),
    "PPO_MICRO_BATCH_SIZE_PER_GPU": get("actor.ppo_micro_batch_size_per_gpu"),
    "LEARNING_RATE": get("actor.learning_rate"),
    "FSDP_MODEL_DTYPE": get("actor.fsdp_model_dtype"),
    "ENABLE_GRADIENT_CHECKPOINTING": get("actor.enable_gradient_checkpointing"),
    "ACTOR_FSDP_PARAM_OFFLOAD": get("actor.fsdp_param_offload"),
    "ACTOR_FSDP_OPTIMIZER_OFFLOAD": get("actor.fsdp_optimizer_offload"),
    "REF_FSDP_PARAM_OFFLOAD": get("ref.fsdp_param_offload"),
    "ROLLOUT_TP_SIZE": get("rollout.tensor_model_parallel_size"),
    "ROLLOUT_MAX_MODEL_LEN": get("rollout.max_model_len"),
    "ROLLOUT_MAX_NUM_BATCHED_TOKENS": get("rollout.max_num_batched_tokens"),
    "ROLLOUT_MAX_NUM_SEQS": get("rollout.max_num_seqs"),
    "ROLLOUT_GPU_MEMORY_UTILIZATION": get("rollout.gpu_memory_utilization"),
    "ROLLOUT_TEMPERATURE": get("rollout.temperature"),
    "ROLLOUT_N": get("rollout.n"),
    "ROLLOUT_ENABLE_CHUNKED_PREFILL": get("rollout.enable_chunked_prefill"),
    "ROLLOUT_CALCULATE_LOG_PROBS": get("rollout.calculate_log_probs"),
    "ROLLOUT_DISABLE_LOG_STATS": get("rollout.disable_log_stats"),
    "LOG_PROB_MICRO_BATCH_SIZE": get("rollout.log_prob_micro_batch_size"),
    "ROLLOUT_AGENT_NUM_WORKERS_PER_GPU": get("rollout.agent_num_workers_per_gpu"),
    "ATTN_IMPLEMENTATION": get("rollout.attn_implementation"),
    "FULL_LOGIT_DISTILLATION": get("distillation.full_logit_distillation"),
    "INCLUDE_ENVIRONMENT_FEEDBACK": get("distillation.include_environment_feedback"),
    "ENVIRONMENT_FEEDBACK_ONLY_WITHOUT_SOLUTION": get("distillation.environment_feedback_only_without_solution"),
    "DONT_REPROMPT_ON_SELF_SUCCESS": get("distillation.dont_reprompt_on_self_success"),
    "REPROMPT_TEMPLATE": get("distillation.reprompt_template"),
    "FEEDBACK_TEMPLATE": get("distillation.feedback_template"),
    "SELF_DISTILLATION_TOPK": get("distillation.distillation_topk"),
    "SELF_DISTILLATION_ADD_TAIL": get("distillation.distillation_add_tail"),
    "SELF_DISTILLATION_ALPHA": get("distillation.alpha"),
    "SELF_DISTILLATION_IS_CLIP": get("distillation.is_clip"),
    "SELF_DISTILLATION_MAX_REPROMPT_LEN": get("distillation.max_reprompt_len"),
    "SELF_DISTILLATION_TEACHER_REG": get("distillation.teacher_regularization"),
    "SELF_DISTILLATION_TEACHER_UPDATE_RATE": get("distillation.teacher_update_rate"),
}

for key, value in pairs.items():
    rendered = shlex.quote(norm(value))
    print(f'if [ -z "${{{key}:-}}" ]; then {key}={rendered}; fi')
PY
}

eval "$(yaml_exports)"

DATASET="${DATASET:-$DEFAULT_DATASET}"
MODEL_SELECTOR="${MODEL_SELECTOR:-${MODEL:-}}"

model_profile_exports() {
  local selector="$1"
  "$CONFIG_PYTHON_BIN" - "$TRAINING_CONFIG_PATH" "$selector" <<'PY'
import shlex
import sys
import yaml

config_path = sys.argv[1]
selector = sys.argv[2]

with open(config_path, "r", encoding="utf-8") as f:
    root = yaml.safe_load(f) or {}

profile = (((root.get("sdpo") or {}).get("model_profiles") or {}).get(selector) or {})

if not profile:
    raise SystemExit(0)

def get(path, default=None):
    cur = profile
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur

def norm(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)

pairs = {
    "TRAIN_BATCH_SIZE": get("data.train_batch_size"),
    "VAL_BATCH_SIZE": get("data.val_batch_size"),
    "ENABLE_ACTIVATION_OFFLOAD": get("model.enable_activation_offload"),
    "USE_DYNAMIC_BSZ": get("actor.use_dynamic_bsz"),
    "PPO_MINI_BATCH_SIZE": get("actor.ppo_mini_batch_size"),
    "PPO_MICRO_BATCH_SIZE_PER_GPU": get("actor.ppo_micro_batch_size_per_gpu"),
    "ACTOR_FSDP_PARAM_OFFLOAD": get("actor.fsdp_param_offload"),
    "ACTOR_FSDP_OPTIMIZER_OFFLOAD": get("actor.fsdp_optimizer_offload"),
    "REF_FSDP_PARAM_OFFLOAD": get("ref.fsdp_param_offload"),
    "ROLLOUT_GPU_MEMORY_UTILIZATION": get("rollout.gpu_memory_utilization"),
    "ROLLOUT_MAX_NUM_BATCHED_TOKENS": get("rollout.max_num_batched_tokens"),
    "ROLLOUT_MAX_NUM_SEQS": get("rollout.max_num_seqs"),
    "ROLLOUT_N": get("rollout.n"),
    "LOG_PROB_MICRO_BATCH_SIZE": get("rollout.log_prob_micro_batch_size"),
    "ROLLOUT_AGENT_NUM_WORKERS_PER_GPU": get("rollout.agent_num_workers_per_gpu"),
    "FULL_LOGIT_DISTILLATION": get("distillation.full_logit_distillation"),
    "SELF_DISTILLATION_TOPK": get("distillation.distillation_topk"),
    "SELF_DISTILLATION_ADD_TAIL": get("distillation.distillation_add_tail"),
}

for key, value in pairs.items():
    if value is None:
        continue
    print(f"{key}={shlex.quote(norm(value))}")
PY
}

apply_model_profile() {
  local selector="$1"
  eval "$(model_profile_exports "$selector")"
}

resolve_model_spec() {
  local selector="$1"
  case "$selector" in
    qwen2.5-coder-3b)
      MODEL_SELECTOR="$selector"
      MODEL_ENV="qwen2.5-coder-3b"
      BASE_MODEL_PATH="models/qwen2.5-coder-3b"
      ENABLE_THINKING="false"
      REMOVE_THINKING_FROM_DEMONSTRATION="true"
      ;;
    qwen2.5-coder-7b)
      MODEL_SELECTOR="$selector"
      MODEL_ENV="qwen2.5-coder-7b"
      BASE_MODEL_PATH="models/qwen2.5-coder-7b"
      ENABLE_THINKING="false"
      REMOVE_THINKING_FROM_DEMONSTRATION="true"
      ;;
    qwen3-4b-think)
      MODEL_SELECTOR="$selector"
      MODEL_ENV="qwen3-4b-think"
      BASE_MODEL_PATH="models/qwen3-4b"
      ENABLE_THINKING="true"
      REMOVE_THINKING_FROM_DEMONSTRATION="false"
      ;;
    qwen3-4b-nothink)
      MODEL_SELECTOR="$selector"
      MODEL_ENV="qwen3-4b-nothink"
      BASE_MODEL_PATH="models/qwen3-4b"
      ENABLE_THINKING="false"
      REMOVE_THINKING_FROM_DEMONSTRATION="true"
      ;;
    qwen3-8b-think)
      MODEL_SELECTOR="$selector"
      MODEL_ENV="qwen3-8b-think"
      BASE_MODEL_PATH="models/qwen3-8b"
      ENABLE_THINKING="true"
      REMOVE_THINKING_FROM_DEMONSTRATION="false"
      ;;
    qwen3-8b-nothink)
      MODEL_SELECTOR="$selector"
      MODEL_ENV="qwen3-8b-nothink"
      BASE_MODEL_PATH="models/qwen3-8b"
      ENABLE_THINKING="false"
      REMOVE_THINKING_FROM_DEMONSTRATION="true"
      ;;
    *)
      echo "Unsupported MODEL_SELECTOR: $selector" >&2
      echo "Supported models:" >&2
      print_supported_models >&2
      return 1
      ;;
  esac
}

get_requested_model_selectors() {
  if [ -n "${MODELS:-}" ]; then
    if [ "${MODELS}" = "all" ]; then
      printf '%s\n' "${SUPPORTED_MODEL_SELECTORS[@]}"
    else
      echo "${MODELS}" | tr ',' '\n' | sed '/^$/d'
    fi
    return 0
  fi

  if [ -n "${MODEL_SELECTOR:-${MODEL_ENV:-}}" ]; then
    printf '%s\n' "${MODEL_SELECTOR:-${MODEL_ENV:-}}"
    return 0
  fi

  printf '%s\n' "${DEFAULT_MODEL_SELECTORS[@]}"
}

resolve_dataset_config() {
  case "$DATASET" in
    bird)
      TRAIN_FILE="data/training/sdpo/bird/train.parquet"
      EVAL_FILE="data/training/sdpo/bird/val.parquet"
      SEED_DATASET_SOURCE="bird"
      SEED_DATA_DIR="data/BIRD"
      SEED_SPLIT="train"
      SEED_DATABASE_DIR=""
      SEED_DATA_FILE=""
      ;;
    synsql)
      TRAIN_FILE="data/training/sdpo/synsql/train.parquet"
      EVAL_FILE="data/training/sdpo/synsql/val.parquet"
      SEED_DATASET_SOURCE="synsql"
      SEED_DATA_DIR="data/SynSQL-2.5M"
      SEED_SPLIT="full"
      SEED_DATABASE_DIR=""
      SEED_DATA_FILE=""
      ;;
    spider)
      TRAIN_FILE="data/training/sdpo/spider/train.parquet"
      EVAL_FILE="data/training/sdpo/spider/val.parquet"
      SEED_DATASET_SOURCE="spider"
      SEED_DATA_DIR="data/Spider"
      SEED_SPLIT="train"
      SEED_DATABASE_DIR="data/Spider/database"
      SEED_DATA_FILE="data/Spider/train_spider.json"
      ;;
    *)
      echo "Unsupported DATASET: $DATASET" >&2
      echo "Supported datasets: bird, synsql, spider" >&2
      return 1
      ;;
  esac
}

compute_agent_loop_workers() {
  local workers_per_gpu="${ROLLOUT_AGENT_NUM_WORKERS_PER_GPU:-2}"
  local total_gpus="${NUM_GPUS_PER_NODE:-1}"
  local workers=$(( workers_per_gpu * total_gpus ))
  if [ "$workers" -lt 1 ]; then
    workers=1
  fi
  echo "$workers"
}

ensure_training_runtime() {
  if [ ! -x "$PYTHON_BIN" ]; then
    echo "Python runtime not found: $PYTHON_BIN" >&2
    return 1
  fi

  (
    cd "$PROJECT_ROOT"
    "$PYTHON_BIN" - <<'PY'
import flash_attn
import ray
import torch
import transformers
import verl
import vllm

print("python:", __import__("sys").executable)
print("torch:", torch.__version__)
print("ray:", ray.__version__)
print("transformers:", transformers.__version__)
print("flash_attn:", flash_attn.__version__)
print("vllm:", vllm.__version__)
print("verl:", getattr(verl, "__file__", "imported"))
PY
  )
}

ensure_seed_dataset() {
  resolve_dataset_config

  if [ -f "$TRAIN_FILE" ] && [ -f "$EVAL_FILE" ]; then
    return 0
  fi

  echo "Building missing SDPO seed dataset for ${DATASET} ..."
  mkdir -p "$(dirname "$TRAIN_FILE")"

  local cmd=(
    "$PYTHON_BIN" src/utils/training/sdpo_seed_dataset.py
    --dataset-source "$SEED_DATASET_SOURCE"
    --data-dir "$SEED_DATA_DIR"
    --split "$SEED_SPLIT"
    --output-dir "$(dirname "$TRAIN_FILE")"
    --sample-size "$SEED_DATASET_SAMPLE_SIZE"
    --val-ratio "$SEED_DATASET_VAL_RATIO"
    --seed "$SEED_DATASET_SEED"
  )

  if [ -n "$SEED_DATA_FILE" ]; then
    cmd+=(--data-file "$SEED_DATA_FILE")
  fi
  if [ -n "$SEED_DATABASE_DIR" ]; then
    cmd+=(--database-dir "$SEED_DATABASE_DIR")
  fi

  (
    cd "$PROJECT_ROOT"
    "${cmd[@]}"
  )
}

find_latest_actor_ckpt() {
  local checkpoint_root="$1"
  if [ ! -d "$checkpoint_root" ]; then
    return 1
  fi

  local latest_step_dir
  latest_step_dir="$(find "$checkpoint_root" -maxdepth 2 -type d -name 'global_step_*' | sort -V | tail -n 1)"
  if [ -z "$latest_step_dir" ]; then
    return 1
  fi

  if [ -d "${latest_step_dir}/actor/huggingface" ]; then
    echo "${latest_step_dir}/actor/huggingface"
  elif [ -d "${latest_step_dir}/actor" ]; then
    echo "${latest_step_dir}/actor"
  elif [ -d "${latest_step_dir}/huggingface" ]; then
    echo "${latest_step_dir}/huggingface"
  else
    echo "${latest_step_dir}"
  fi
}

prepare_run_context() {
  local selector="$1"
  resolve_model_spec "$selector"
  resolve_dataset_config
  apply_model_profile "$selector"

  MODEL_PATH="${MODEL_PATH:-$BASE_MODEL_PATH}"
  RUN_ASYNC="${RUN_ASYNC:-false}"
  DELAY="${DELAY:-0}"
  AGENT_LOOP_NUM_WORKERS="$(compute_agent_loop_workers)"

  export ENABLE_THINKING
  export MODEL_SELECTOR
  export MODEL_ENV
  export MODEL_PATH
  export BASE_MODEL_PATH
  export REMOVE_THINKING_FROM_DEMONSTRATION
  export TRAIN_FILE
  export EVAL_FILE
  export TRAIN_BATCH_SIZE
  export VAL_BATCH_SIZE
  export ENABLE_ACTIVATION_OFFLOAD
  export PPO_MINI_BATCH_SIZE
  export PPO_MICRO_BATCH_SIZE_PER_GPU
  export ACTOR_FSDP_PARAM_OFFLOAD
  export ACTOR_FSDP_OPTIMIZER_OFFLOAD
  export REF_FSDP_PARAM_OFFLOAD
  export ROLLOUT_GPU_MEMORY_UTILIZATION
  export ROLLOUT_MAX_NUM_BATCHED_TOKENS
  export ROLLOUT_MAX_NUM_SEQS
  export ROLLOUT_N
  export LOG_PROB_MICRO_BATCH_SIZE
  export ROLLOUT_AGENT_NUM_WORKERS_PER_GPU
  export AGENT_LOOP_NUM_WORKERS
}

get_parallel_gpu_groups() {
  local groups="${PARALLEL_GPU_GROUPS:-}"
  if [ -z "$groups" ]; then
    return 0
  fi
  echo "$groups" | tr ';' '\n' | sed '/^$/d'
}

should_launch_parallel_top_level() {
  local model_count="$1"

  if [ "${SDPO_PARALLEL_CHILD:-0}" = "1" ]; then
    return 1
  fi

  if [ "${PARALLEL_ENABLED:-false}" != "true" ]; then
    return 1
  fi

  if [ "$model_count" -le 1 ]; then
    return 1
  fi

  return 0
}

launch_parallel_model_jobs() {
  local entry_script="$1"
  local stage_name="$2"
  shift 2

  mapfile -t requested_models < <(get_requested_model_selectors)
  mapfile -t gpu_groups < <(get_parallel_gpu_groups)

  if [ "${#gpu_groups[@]}" -lt "${#requested_models[@]}" ]; then
    echo "Not enough parallel GPU groups for ${#requested_models[@]} models." >&2
    echo "Configured groups:" >&2
    printf '%s\n' "${gpu_groups[@]}" >&2
    return 1
  fi

  local launcher_log_dir="${PROJECT_ROOT}/logs/training/sdpo/launcher"
  mkdir -p "$launcher_log_dir"
  local timestamp
  timestamp="$(date +"%Y%m%d_%H%M%S")"
  local launcher_log="${launcher_log_dir}/${stage_name}_${DATASET}_${timestamp}.log"

  echo "========================================================================" | tee "$launcher_log"
  echo "${stage_name} | dataset=${DATASET} | mode=parallel" | tee -a "$launcher_log"
  echo "models=${requested_models[*]}" | tee -a "$launcher_log"
  echo "gpu_groups=${gpu_groups[*]}" | tee -a "$launcher_log"
  echo "checkpoint save_freq=${SAVE_FREQ} | test_freq=${TEST_FREQ}" | tee -a "$launcher_log"
  echo "========================================================================" | tee -a "$launcher_log"

  local pids=()
  local child_logs=()
  local i
  for i in "${!requested_models[@]}"; do
    local selector="${requested_models[$i]}"
    local gpu_group="${gpu_groups[$i]}"
    local child_log="${launcher_log_dir}/${stage_name}_${selector}_${DATASET}_${timestamp}.log"

    echo "Launching ${selector} on GPUs ${gpu_group}" | tee -a "$launcher_log"

    if [ "${DRY_RUN:-0}" = "1" ]; then
      printf 'CUDA_VISIBLE_DEVICES=%q SDPO_PARALLEL_CHILD=1 MODEL_SELECTOR=%q DATASET=%q NUM_GPUS_PER_NODE=%q GPU_ENV=%q bash %q ' \
        "$gpu_group" "$selector" "$DATASET" "$NUM_GPUS_PER_NODE" "$GPU_ENV" "$entry_script" | tee -a "$launcher_log"
      printf '%q ' "$@" | tee -a "$launcher_log"
      echo | tee -a "$launcher_log"
      continue
    fi

    env \
      CUDA_VISIBLE_DEVICES="$gpu_group" \
      SDPO_PARALLEL_CHILD=1 \
      MODEL_SELECTOR="$selector" \
      DATASET="$DATASET" \
      NUM_GPUS_PER_NODE="$NUM_GPUS_PER_NODE" \
      GPU_ENV="$GPU_ENV" \
      PYTHONUNBUFFERED=1 \
      bash "$entry_script" "$@" > "$child_log" 2>&1 &

    pids+=("$!")
    child_logs+=("$child_log")
    echo "PID=$! | log=${child_log}" | tee -a "$launcher_log"
  done

  if [ "${DRY_RUN:-0}" = "1" ]; then
    return 0
  fi

  local status=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      status=1
      echo "FAILED pid=${pids[$i]} log=${child_logs[$i]}" | tee -a "$launcher_log"
    else
      echo "DONE pid=${pids[$i]} log=${child_logs[$i]}" | tee -a "$launcher_log"
    fi
  done

  return "$status"
}

run_or_print_command() {
  local main_log="$1"
  shift

  if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%q ' "$@"
    echo
    return 0
  fi

  if [ "${RUN_ASYNC}" = "1" ]; then
    "$@" >> "$main_log" 2>&1 &
    echo "Launched in background. Log: $main_log"
    echo "PID: $!"
  else
    "$@" 2>&1 | tee "$main_log"
  fi
}
