#!/bin/bash

SDPO_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SDPO_COMMON_DIR}/../../.." && pwd)"
SDPO_CONFIG_PATH="${PROJECT_ROOT}/src/config/sdpo.yaml"
MODEL_TRAINING_CONFIG_PATH="${PROJECT_ROOT}/src/config/model_training.yaml"
LOG_CONFIG_PATH="${PROJECT_ROOT}/src/config/log.yaml"

# Ray 2.49 tries to inspect parent processes for `uv run` by default. In our
# launcher environment psutil can fail on transient/missing procfs entries.
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"

load_project_env() {
  local env_file="${PROJECT_ROOT}/.env"
  if [ ! -f "$env_file" ]; then
    return 0
  fi

  set -a
  # shellcheck source=/dev/null
  source "$env_file"
  set +a
}

log_exports() {
  python - "$LOG_CONFIG_PATH" "$PROJECT_ROOT" <<'PY'
import shlex
import os
import sys
import yaml

config_path = sys.argv[1]
project_root = sys.argv[2]


def read_yaml(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def get(mapping, path, default=None):
    cur = mapping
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
    if isinstance(value, list):
        return "[" + ",".join(repr(str(item)) for item in value) + "]"
    return str(value).replace("${PROJECT_ROOT}", project_root)


cfg = read_yaml(config_path).get("logging", {}) or {}
project_name = os.environ.get("WANDB_PROJECT") or get(cfg, "wandb.project_name")
wandb_entity = os.environ.get("WANDB_ENTITY") or get(cfg, "wandb.entity")

pairs = {
    "TRAINER_LOGGER": get(cfg, "trainer.logger"),
    "PROJECT_NAME": project_name,
    "WANDB_PROJECT": project_name,
    "WANDB_MODE": get(cfg, "wandb.mode"),
    "WANDB_ENTITY": wandb_entity,
    "WANDB_DIR": get(cfg, "wandb.dir"),
    "WANDB_CACHE_DIR": get(cfg, "wandb.cache_dir"),
    "WANDB_CONFIG_DIR": get(cfg, "wandb.config_dir"),
    "WANDB_DATA_DIR": get(cfg, "wandb.data_dir"),
    "WANDB_BASE_URL": get(cfg, "wandb.base_url"),
    "WANDB_SILENT": get(cfg, "wandb.silent"),
    "WANDB_CONSOLE": get(cfg, "wandb.console"),
}

for key, value in pairs.items():
    rendered = shlex.quote(norm(value))
    if value is not None:
        print(f'if [ -z "${{{key}:-}}" ]; then export {key}={rendered}; fi')
PY
}

load_log_config() {
  eval "$(log_exports)"
  TRAINER_LOGGER="${TRAINER_LOGGER:-['wandb','file']}"
  export TRAINER_LOGGER
}

ensure_wandb_dirs() {
  local var path
  for var in WANDB_DIR WANDB_CACHE_DIR WANDB_CONFIG_DIR WANDB_DATA_DIR; do
    path="${!var:-}"
    if [ -n "$path" ]; then
      mkdir -p "$path"
    fi
  done
}

load_project_env
load_log_config
ensure_wandb_dirs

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

for arg in "$@"; do
  case "$arg" in
    --dry-run)
      export DRY_RUN=1
      ;;
  esac
done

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
  python - "$SDPO_CONFIG_PATH" <<'PY'
import shlex
import sys
import yaml

sdpo_config_path = sys.argv[1]


def read_yaml(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def deep_update(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


sdpo_root = read_yaml(sdpo_config_path)
sdpo_cfg = sdpo_root.get("sdpo", {}) or sdpo_root.get("training", {}) or {}
if "semantic" in sdpo_root and "semantic" not in sdpo_cfg:
    sdpo_cfg = deep_update({"semantic": sdpo_root["semantic"]}, sdpo_cfg)
cfg = sdpo_cfg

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
    "PROJECT_NAME": get("runtime.project_name"),
    "WANDB_PROJECT": get("runtime.project_name"),
    "WANDB_ENTITY": get("runtime.wandb_entity"),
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
    "LORA_PROFILE": get("lora.profile"),
    "SDPO_THROUGHPUT_PROFILE": get("throughput.profile"),
    "LORA_RANK": get("lora.rank"),
    "LORA_ALPHA": get("lora.alpha"),
    "LORA_TARGET_MODULES": get("lora.target_modules"),
    "ROLLOUT_PROMPT_LENGTH": get("rollout.prompt_length"),
    "ROLLOUT_RESPONSE_LENGTH": get("rollout.response_length"),
    "SDPO_POLICY_LOSS_MODE": get("policy.loss_mode"),
    "SDPO_ACTOR_USE_KL_LOSS": get("policy.actor_use_kl_loss"),
    "ADV_ESTIMATOR": get("algorithm.adv_estimator"),
    "NORM_ADV_BY_STD_IN_GRPO": get("algorithm.norm_adv_by_std_in_grpo"),
    "ROLLOUT_IS_MODE": get("algorithm.rollout_is_mode"),
    "ROLLOUT_IS_THRESHOLD": get("algorithm.rollout_is_threshold"),
    "SDPO_REWARD_MANAGER_SOURCE": get("reward.manager_source"),
    "SDPO_REWARD_MANAGER_NAME": get("reward.manager_name"),
    "SDPO_REWARD_MANAGER_MODULE_PATH": get("reward.manager_module_path"),
    "SDPO_REWARD_MODEL_USE_REWARD_LOOP": get("reward.model_use_reward_loop"),
    "SDPO_STAGE1_PROMPT_KEY": get("stages.stage1.prompt_key"),
    "SDPO_STAGE1_CUSTOM_REWARD_FUNCTION_NAME": get("stages.stage1.custom_reward_function_name"),
    "SDPO_STAGE1_CUSTOM_REWARD_FUNCTION_PATH": get("stages.stage1.custom_reward_function_path"),
    "SDPO_STAGE1_TEACHER_SIGNAL": get("stages.stage1.teacher_signal"),
    "SDPO_STAGE2_PROMPT_KEY": get("stages.stage2.prompt_key"),
    "SDPO_STAGE2_CUSTOM_REWARD_FUNCTION_NAME": get("stages.stage2.custom_reward_function_name"),
    "SDPO_STAGE2_CUSTOM_REWARD_FUNCTION_PATH": get("stages.stage2.custom_reward_function_path"),
    "SDPO_STAGE2_TEACHER_SIGNAL": get("stages.stage2.teacher_signal"),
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
    "SELF_DISTILLATION_USE_SPAN_TARGET_MASK": get("distillation.use_span_target_mask"),
    "STAGE2_REJECT_CLIPPED_RESPONSES": get("distillation.stage2_reject_clipped_responses"),
    "STAGE2_MAX_NON_ANSWER_PREFIX_CHARS": get("distillation.stage2_max_non_answer_prefix_chars"),
    "STAGE2_MAX_NON_ANSWER_SUFFIX_CHARS": get("distillation.stage2_max_non_answer_suffix_chars"),
    "SELF_DISTILLATION_SUCCESS_REWARD_THRESHOLD": get("distillation.success_reward_threshold"),
    "SELF_DISTILLATION_REPROMPT_TRUNCATION": get("distillation.reprompt_truncation"),
    "REPROMPT_TEMPLATE": get("distillation.reprompt_template"),
    "SOLUTION_TEMPLATE": get("distillation.solution_template"),
    "FEEDBACK_TEMPLATE": get("distillation.feedback_template"),
    "SELF_DISTILLATION_TOPK": get("distillation.distillation_topk"),
    "SELF_DISTILLATION_ADD_TAIL": get("distillation.distillation_add_tail"),
    "SELF_DISTILLATION_ALPHA": get("distillation.alpha"),
    "SELF_DISTILLATION_IS_CLIP": get("distillation.is_clip"),
    "SELF_DISTILLATION_MAX_REPROMPT_LEN": get("distillation.max_reprompt_len"),
    "SELF_DISTILLATION_TEACHER_REG": get("distillation.teacher_regularization"),
    "SELF_DISTILLATION_TEACHER_UPDATE_RATE": get("distillation.teacher_update_rate"),
}

stage1_cfg = get("stages.stage1", {}) or {}
stage2_cfg = get("stages.stage2", {}) or {}
runtime_cfg = get("runtime", {}) or {}

stage_pairs = {
    "SDPO_STAGE1_STAGE_NAME": stage1_cfg.get("stage_name"),
    "SDPO_STAGE1_STAGE_ROLE": stage1_cfg.get("stage_role"),
    "SDPO_STAGE1_OUTPUT_DIR_NAME": stage1_cfg.get("output_dir_name"),
    "SDPO_STAGE1_RUN_ID_PREFIX": stage1_cfg.get("run_id_prefix"),
    "SDPO_STAGE1_MAIN_LOG_PREFIX": stage1_cfg.get("main_log_prefix"),
    "SDPO_STAGE1_ROLLOUT_SUFFIX": stage1_cfg.get("rollout_suffix"),
    "SDPO_STAGE1_RAY_STAGE_TAG": stage1_cfg.get("ray_stage_tag"),
    "SDPO_STAGE2_STAGE_NAME": stage2_cfg.get("stage_name"),
    "SDPO_STAGE2_STAGE_ROLE": stage2_cfg.get("stage_role"),
    "SDPO_STAGE2_OUTPUT_DIR_NAME": stage2_cfg.get("output_dir_name"),
    "SDPO_STAGE2_RUN_ID_PREFIX": stage2_cfg.get("run_id_prefix"),
    "SDPO_STAGE2_MAIN_LOG_PREFIX": stage2_cfg.get("main_log_prefix"),
    "SDPO_STAGE2_ROLLOUT_SUFFIX": stage2_cfg.get("rollout_suffix"),
    "SDPO_STAGE2_RAY_STAGE_TAG": stage2_cfg.get("ray_stage_tag"),
    "SDPO_STAGE2_INIT_MODE_DEFAULT": stage2_cfg.get("init_mode_default"),
    "SDPO_STAGE2_STAGE1_OUTPUT_DIR_NAME": stage2_cfg.get("stage1_output_dir_name"),
}

for key, value in stage_pairs.items():
    if value is None:
        continue
    pairs[key] = value

for key, value in pairs.items():
    rendered = shlex.quote(norm(value))
    print(f'if [ -z "${{{key}:-}}" ]; then {key}={rendered}; fi')
PY
}

apply_sdpo_training_flavor() {
  local flavor="${SDPO_TRAINING_FLAVOR:-${TRAINING_FLAVOR:-}}"

  if [ -z "$flavor" ]; then
    if [ -n "${SDPO_CHECKPOINT_FLAVOR:-}" ]; then
      flavor="$SDPO_CHECKPOINT_FLAVOR"
    else
      flavor="auto"
    fi
  fi

  case "$flavor" in
    auto|"")
      if [ "${LORA_RANK:-0}" -gt 0 ] 2>/dev/null || [ -n "${LORA_ADAPTER_PATH:-}" ]; then
        SDPO_TRAINING_FLAVOR="lora"
      else
        SDPO_TRAINING_FLAVOR="full"
      fi
      ;;
    lora|LoRA|LORA)
      SDPO_TRAINING_FLAVOR="lora"
      LORA_RANK="${LORA_RANK:-128}"
      if [ "${LORA_RANK:-0}" -le 0 ] 2>/dev/null; then
        LORA_RANK=128
      fi
      LORA_ALPHA="${LORA_ALPHA:-$LORA_RANK}"
      if [ -z "${LORA_PROFILE:-}" ]; then
        LORA_PROFILE="lora${LORA_RANK}"
      fi
      SDPO_CHECKPOINT_FLAVOR="${SDPO_CHECKPOINT_FLAVOR:-lora}"
      ;;
    full|FULL|non_lora|non-lora|nolora|no_lora|none)
      SDPO_TRAINING_FLAVOR="full"
      LORA_PROFILE=""
      LORA_RANK=0
      LORA_ALPHA=0
      unset LORA_ADAPTER_PATH
      SDPO_CHECKPOINT_FLAVOR="full"
      ;;
    *)
      echo "Unsupported SDPO_TRAINING_FLAVOR=${flavor}; expected auto, lora, or full." >&2
      exit 1
      ;;
  esac

  export SDPO_TRAINING_FLAVOR
  export LORA_PROFILE
  export LORA_RANK
  export LORA_ALPHA
  export LORA_ADAPTER_PATH
  export SDPO_CHECKPOINT_FLAVOR
}

eval "$(yaml_exports)"

# Optional run-level overrides. These are useful for rescue runs where we want
# to keep the shared YAML stable while changing optimizer behavior.
LEARNING_RATE="${SDPO_LEARNING_RATE:-$LEARNING_RATE}"
LR_WARMUP_STEPS="${SDPO_LR_WARMUP_STEPS:-${LR_WARMUP_STEPS:--1}}"
LR_WARMUP_STEPS_RATIO="${SDPO_LR_WARMUP_STEPS_RATIO:-${LR_WARMUP_STEPS_RATIO:-0.0}}"
LR_SCHEDULER_TYPE="${SDPO_LR_SCHEDULER_TYPE:-${LR_SCHEDULER_TYPE:-constant}}"
export LEARNING_RATE LR_WARMUP_STEPS LR_WARMUP_STEPS_RATIO LR_SCHEDULER_TYPE

apply_sdpo_training_flavor

DATASET="${DATASET:-$DEFAULT_DATASET}"
MODEL_SELECTOR="${MODEL_SELECTOR:-${MODEL:-}}"

lora_profile_exports() {
  local profile_name="$1"
  python - "$MODEL_TRAINING_CONFIG_PATH" "$profile_name" <<'PY'
import shlex
import sys
import yaml

model_training_config_path = sys.argv[1]
profile_name = sys.argv[2]


def read_yaml(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def profile_map(root):
    return (
        ((root.get("model_training") or {}).get("lora_profiles") or {})
        or ((root.get("training") or {}).get("lora_profiles") or {})
    )


profiles = profile_map(read_yaml(model_training_config_path))
profile = profiles.get(profile_name) or {}

if not profile:
    available = ", ".join(sorted(profiles))
    raise SystemExit(f"Unknown LORA_PROFILE={profile_name}. Available profiles: {available}")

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
    "LORA_RANK": get("lora.rank"),
    "LORA_ALPHA": get("lora.alpha"),
    "LORA_TARGET_MODULES": get("lora.target_modules"),
}

for key, value in pairs.items():
    if value is None:
        continue
    print(f"{key}={shlex.quote(norm(value))}")
PY
}

apply_lora_profile() {
  local profile_name="${LORA_PROFILE:-}"
  if [ -z "$profile_name" ]; then
    return 0
  fi
  eval "$(lora_profile_exports "$profile_name")"
}

throughput_profile_exports() {
  local profile_name="$1"
  python - "$MODEL_TRAINING_CONFIG_PATH" "$profile_name" <<'PY'
import shlex
import sys
import yaml

model_training_config_path = sys.argv[1]
profile_name = sys.argv[2]


def read_yaml(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def profile_map(root):
    return (
        ((root.get("model_training") or {}).get("throughput_profiles") or {})
        or ((root.get("training") or {}).get("throughput_profiles") or {})
    )


profiles = profile_map(read_yaml(model_training_config_path))
profile = profiles.get(profile_name) or {}

if not profile:
    available = ", ".join(sorted(profiles))
    raise SystemExit(f"Unknown SDPO_THROUGHPUT_PROFILE={profile_name}. Available profiles: {available}")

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
    "DATALOADER_NUM_WORKERS": get("trainer.dataloader_num_workers"),
    "REWARD_MANAGER_NUM_PROCESSES": get("trainer.reward_manager_num_processes"),
    "TOTAL_EPOCHS": get("trainer.total_epochs"),
    "SAVE_FREQ": get("trainer.save_freq"),
    "TEST_FREQ": get("trainer.test_freq"),
    "ENABLE_ACTIVATION_OFFLOAD": get("model.enable_activation_offload"),
    "USE_DYNAMIC_BSZ": get("actor.use_dynamic_bsz"),
    "PPO_MINI_BATCH_SIZE": get("actor.ppo_mini_batch_size"),
    "PPO_MICRO_BATCH_SIZE_PER_GPU": get("actor.ppo_micro_batch_size_per_gpu"),
    "ENABLE_GRADIENT_CHECKPOINTING": get("actor.enable_gradient_checkpointing"),
    "ACTOR_FSDP_PARAM_OFFLOAD": get("actor.fsdp_param_offload"),
    "ACTOR_FSDP_OPTIMIZER_OFFLOAD": get("actor.fsdp_optimizer_offload"),
    "REF_FSDP_PARAM_OFFLOAD": get("ref.fsdp_param_offload"),
    "ROLLOUT_TP_SIZE": get("rollout.tensor_model_parallel_size"),
    "ROLLOUT_GPU_MEMORY_UTILIZATION": get("rollout.gpu_memory_utilization"),
    "ROLLOUT_MAX_NUM_BATCHED_TOKENS": get("rollout.max_num_batched_tokens"),
    "ROLLOUT_MAX_NUM_SEQS": get("rollout.max_num_seqs"),
    "ROLLOUT_N": get("rollout.n"),
    "LOG_PROB_MICRO_BATCH_SIZE": get("rollout.log_prob_micro_batch_size"),
    "ROLLOUT_AGENT_NUM_WORKERS_PER_GPU": get("rollout.agent_num_workers_per_gpu"),
}

for key, value in pairs.items():
    if value is None:
        continue
    print(f"{key}={shlex.quote(norm(value))}")
PY
}

apply_throughput_profile() {
  local profile_name="${SDPO_THROUGHPUT_PROFILE:-}"
  case "$profile_name" in
    ""|off|none|baseline|false|0)
      return 0
      ;;
  esac
  eval "$(throughput_profile_exports "$profile_name")"
}

apply_runtime_overrides() {
  TRAIN_BATCH_SIZE="${SDPO_TRAIN_BATCH_SIZE:-$TRAIN_BATCH_SIZE}"
  VAL_BATCH_SIZE="${SDPO_VAL_BATCH_SIZE:-$VAL_BATCH_SIZE}"
  PPO_MINI_BATCH_SIZE="${SDPO_PPO_MINI_BATCH_SIZE:-$PPO_MINI_BATCH_SIZE}"
  PPO_MICRO_BATCH_SIZE_PER_GPU="${SDPO_PPO_MICRO_BATCH_SIZE_PER_GPU:-$PPO_MICRO_BATCH_SIZE_PER_GPU}"
  LOG_PROB_MICRO_BATCH_SIZE="${SDPO_LOG_PROB_MICRO_BATCH_SIZE:-$LOG_PROB_MICRO_BATCH_SIZE}"
  SELF_DISTILLATION_TOPK="${SDPO_SELF_DISTILLATION_TOPK:-$SELF_DISTILLATION_TOPK}"
  export TRAIN_BATCH_SIZE VAL_BATCH_SIZE PPO_MINI_BATCH_SIZE PPO_MICRO_BATCH_SIZE_PER_GPU LOG_PROB_MICRO_BATCH_SIZE SELF_DISTILLATION_TOPK
}

default_sdpo_throughput_profile() {
  local selector="$1"
  if [ -n "${SDPO_THROUGHPUT_PROFILE:-}" ]; then
    return 0
  fi

  local selected_profile
  selected_profile="$(
    python - "$MODEL_TRAINING_CONFIG_PATH" "$selector" "${NUM_GPUS_PER_NODE:-}" <<'PY'
import sys
import yaml

config_path, selector, num_gpus = sys.argv[1:4]


def read_yaml(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


cfg = (read_yaml(config_path).get("model_training") or {})
groups = cfg.get("model_size_groups") or {}
defaults = ((cfg.get("throughput_profile_defaults") or {}).get("by_num_gpus_per_node") or {})

size_group = ""
for name, selectors in groups.items():
    if selector in (selectors or []):
        size_group = name
        break

if not size_group:
    raise SystemExit(0)

profile = (defaults.get(str(num_gpus)) or {}).get(size_group)
if profile:
    print(profile)
PY
  )"

  if [ -n "$selected_profile" ]; then
    SDPO_THROUGHPUT_PROFILE="$selected_profile"
  fi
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

short_model_tag() {
  case "$1" in
    qwen2.5-coder-3b) echo "q25c3" ;;
    qwen2.5-coder-7b) echo "q25c7" ;;
    qwen3-4b-think) echo "q34t" ;;
    qwen3-4b-nothink) echo "q34n" ;;
    qwen3-8b-think) echo "q38t" ;;
    qwen3-8b-nothink) echo "q38n" ;;
    *) echo "$1" | tr -cd '[:alnum:]' | cut -c1-8 ;;
  esac
}

ensure_training_runtime() {
  (
    cd "$PROJECT_ROOT"
    python - <<'PY'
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
    if (
      cd "$PROJECT_ROOT"
      python - "$TRAIN_FILE" "$EVAL_FILE" <<'PY'
import sys

import pandas as pd
from prompt.sdpo import DEDUCTION_TEACHER_BLOCK_TEMPLATE, INDUCTION_TEACHER_BLOCK_TEMPLATE

EXEC_HEADER = DEDUCTION_TEACHER_BLOCK_TEMPLATE.format(execution_result="").strip()
QUERY_HEADER = INDUCTION_TEACHER_BLOCK_TEMPLATE.format(gold_sql="").strip()
MAX_SDPO_PROMPT_CHARS = 200000
MAX_SDPO_TEACHER_BLOCK_CHARS = 200000

def prompt_text(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) > 0:
        value = value[-1]
    if isinstance(value, dict):
        return str(value.get("content", ""))
    if value is None:
        return ""
    return str(value)

for path in sys.argv[1:]:
    df = pd.read_parquet(path)
    if "prompt_deduction" not in df.columns or "prompt_induction" not in df.columns or "prompt_elicit" not in df.columns:
        raise SystemExit(1)
    if "extra_info" not in df.columns:
        raise SystemExit(1)
    for prompt_deduction, prompt_induction in zip(df["prompt_deduction"], df["prompt_induction"], strict=True):
      if "## Gold SQL Query" not in prompt_text(prompt_deduction):
          raise SystemExit(1)
      if "## Execution Result" not in prompt_text(prompt_induction):
          raise SystemExit(1)
      if '"execution_result"' not in prompt_text(prompt_deduction):
          raise SystemExit(1)
      if '"sql"' not in prompt_text(prompt_induction):
          raise SystemExit(1)
      if len(prompt_text(prompt_deduction)) > MAX_SDPO_PROMPT_CHARS:
          raise SystemExit(1)
      if len(prompt_text(prompt_induction)) > MAX_SDPO_PROMPT_CHARS:
          raise SystemExit(1)
    for extra_info in df["extra_info"]:
        if not isinstance(extra_info, dict):
            raise SystemExit(1)
        gt_block = str(extra_info.get("stage2_teacher_gt_query_block", "")).strip()
        if not gt_block or gt_block == QUERY_HEADER:
            raise SystemExit(1)
        gt_exec_block = str(extra_info.get("stage1_teacher_gt_exec_block", "")).strip()
        if not gt_exec_block or gt_exec_block == EXEC_HEADER:
            raise SystemExit(1)
        if len(gt_exec_block) > MAX_SDPO_TEACHER_BLOCK_CHARS:
            raise SystemExit(1)
PY
    ); then
      return 0
    fi

    echo "Existing SDPO seed dataset for ${DATASET} is missing deduction/induction/elicit prompts or privileged signals; rebuilding ..."
  fi

  echo "Building missing SDPO seed dataset for ${DATASET} ..."
  mkdir -p "$(dirname "$TRAIN_FILE")"

  local cmd=(
    python src/utils/training/sdpo_seed_dataset.py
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

  # Check if huggingface dir has actual model weights, not just tokenizer
  if [ -d "${latest_step_dir}/actor/huggingface" ]; then
    if ls "${latest_step_dir}/actor/huggingface"/*.safetensors >/dev/null 2>&1 || \
       ls "${latest_step_dir}/actor/huggingface"/pytorch_model*.bin >/dev/null 2>&1; then
      echo "${latest_step_dir}/actor/huggingface"
      return 0
    fi
  fi

  if [ -d "${latest_step_dir}/actor" ]; then
    echo "${latest_step_dir}/actor"
  elif [ -d "${latest_step_dir}/huggingface" ]; then
    echo "${latest_step_dir}/huggingface"
  else
    echo "${latest_step_dir}"
  fi
}

find_latest_lora_adapter() {
  local checkpoint_root="$1"
  if [ ! -d "$checkpoint_root" ]; then
    return 1
  fi

  local latest_step_dir
  latest_step_dir="$(find "$checkpoint_root" -maxdepth 2 -type d -name 'global_step_*' | sort -V | tail -n 1)"
  if [ -z "$latest_step_dir" ]; then
    return 1
  fi

  if [ -f "${latest_step_dir}/actor/lora_adapter/adapter_config.json" ] && [ -f "${latest_step_dir}/actor/lora_adapter/adapter_model.safetensors" ]; then
    echo "${latest_step_dir}/actor/lora_adapter"
    return 0
  fi

  local adapter_dir
  adapter_dir="$(find "$latest_step_dir" -maxdepth 4 -type d -name lora_adapter | sort -V | tail -n 1)"
  if [ -n "$adapter_dir" ] && [ -f "${adapter_dir}/adapter_config.json" ] && [ -f "${adapter_dir}/adapter_model.safetensors" ]; then
    echo "$adapter_dir"
    return 0
  fi

  return 1
}

prepare_run_context() {
  local selector="$1"
  resolve_model_spec "$selector"
  resolve_dataset_config
  apply_lora_profile
  default_sdpo_throughput_profile "$selector"
  apply_throughput_profile
  apply_runtime_overrides
  apply_sdpo_training_flavor

  if [ -z "${SDPO_CHECKPOINT_FLAVOR:-}" ]; then
    if [ "${LORA_RANK:-0}" -gt 0 ] 2>/dev/null || [ -n "${LORA_ADAPTER_PATH:-}" ]; then
      SDPO_CHECKPOINT_FLAVOR="lora"
    else
      SDPO_CHECKPOINT_FLAVOR="full"
    fi
  fi
  SDPO_CHECKPOINT_ROOT="${SDPO_CHECKPOINT_ROOT:-${PROJECT_ROOT}/checkpoints/training/sdpo/${SDPO_CHECKPOINT_FLAVOR}}"
  SDPO_LOG_FLAVOR="${SDPO_LOG_FLAVOR:-$SDPO_CHECKPOINT_FLAVOR}"
  if [ -n "${SDPO_LOG_STAGE:-}" ]; then
    SDPO_LOG_ROOT="${SDPO_LOG_ROOT:-${PROJECT_ROOT}/logs/training/sdpo/${SDPO_LOG_FLAVOR}/${SDPO_LOG_STAGE}}"
  else
    SDPO_LOG_ROOT="${SDPO_LOG_ROOT:-${PROJECT_ROOT}/logs/training/sdpo/${SDPO_LOG_FLAVOR}}"
  fi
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
  export SDPO_CHECKPOINT_FLAVOR
  export SDPO_CHECKPOINT_ROOT
  export SDPO_LOG_FLAVOR
  export SDPO_LOG_STAGE
  export SDPO_LOG_ROOT
  export TRAIN_FILE
  export EVAL_FILE
  export SDPO_POLICY_LOSS_MODE
  export SDPO_ACTOR_USE_KL_LOSS
  export SDPO_REWARD_MANAGER_SOURCE
  export SDPO_REWARD_MANAGER_NAME
  export SDPO_REWARD_MANAGER_MODULE_PATH
  export SDPO_REWARD_MODEL_USE_REWARD_LOOP
  export SDPO_STAGE1_PROMPT_KEY
  export SDPO_STAGE1_CUSTOM_REWARD_FUNCTION_NAME
  export SDPO_STAGE1_CUSTOM_REWARD_FUNCTION_PATH
  export SDPO_STAGE1_TEACHER_SIGNAL
  export SDPO_STAGE2_PROMPT_KEY
  export SDPO_STAGE2_CUSTOM_REWARD_FUNCTION_NAME
  export SDPO_STAGE2_CUSTOM_REWARD_FUNCTION_PATH
  export SDPO_STAGE2_TEACHER_SIGNAL
  export TRAIN_BATCH_SIZE
  export VAL_BATCH_SIZE
  export DATALOADER_NUM_WORKERS
  export REWARD_MANAGER_NUM_PROCESSES
  export TOTAL_EPOCHS
  export SAVE_FREQ
  export TEST_FREQ
  export ENABLE_ACTIVATION_OFFLOAD
  export SDPO_TRAINING_FLAVOR
  export LORA_PROFILE
  export SDPO_THROUGHPUT_PROFILE
  export LORA_RANK
  export LORA_ALPHA
  export LORA_TARGET_MODULES
  export PPO_MINI_BATCH_SIZE
  export PPO_MICRO_BATCH_SIZE_PER_GPU
  export ACTOR_FSDP_PARAM_OFFLOAD
  export ACTOR_FSDP_OPTIMIZER_OFFLOAD
  export REF_FSDP_PARAM_OFFLOAD
  export ROLLOUT_TP_SIZE
  export ROLLOUT_GPU_MEMORY_UTILIZATION
  export ROLLOUT_MAX_NUM_BATCHED_TOKENS
  export ROLLOUT_MAX_NUM_SEQS
  export ROLLOUT_N
  export LOG_PROB_MICRO_BATCH_SIZE
  export ROLLOUT_AGENT_NUM_WORKERS_PER_GPU
  export AGENT_LOOP_NUM_WORKERS
  export FULL_LOGIT_DISTILLATION
  export INCLUDE_ENVIRONMENT_FEEDBACK
  export ENVIRONMENT_FEEDBACK_ONLY_WITHOUT_SOLUTION
  export DONT_REPROMPT_ON_SELF_SUCCESS
  export SELF_DISTILLATION_USE_SPAN_TARGET_MASK
  export STAGE2_REJECT_CLIPPED_RESPONSES
  export STAGE2_MAX_NON_ANSWER_PREFIX_CHARS
  export STAGE2_MAX_NON_ANSWER_SUFFIX_CHARS
  export SELF_DISTILLATION_SUCCESS_REWARD_THRESHOLD
  export SELF_DISTILLATION_REPROMPT_TRUNCATION
  export REPROMPT_TEMPLATE
  export SOLUTION_TEMPLATE
  export FEEDBACK_TEMPLATE
  export SELF_DISTILLATION_TOPK
  export SELF_DISTILLATION_ADD_TAIL
  export SELF_DISTILLATION_ALPHA
  export SELF_DISTILLATION_IS_CLIP
  export SELF_DISTILLATION_MAX_REPROMPT_LEN
  export SELF_DISTILLATION_TEACHER_REG
  export SELF_DISTILLATION_TEACHER_UPDATE_RATE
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

  requested_models=($(get_requested_model_selectors))
  gpu_groups=($(get_parallel_gpu_groups))

  if [ "${#gpu_groups[@]}" -lt "${#requested_models[@]}" ]; then
    echo "Not enough parallel GPU groups for ${#requested_models[@]} models." >&2
    echo "Configured groups:" >&2
    printf '%s\n' "${gpu_groups[@]}" >&2
    return 1
  fi

  local launcher_log_flavor="${SDPO_LOG_FLAVOR:-${SDPO_CHECKPOINT_FLAVOR:-}}"
  if [ -z "$launcher_log_flavor" ]; then
    if [ "${LORA_RANK:-0}" -gt 0 ] 2>/dev/null || [ -n "${LORA_PROFILE:-}" ] || [ -n "${LORA_ADAPTER_PATH:-}" ]; then
      launcher_log_flavor="lora"
    else
      launcher_log_flavor="full"
    fi
  fi
  local timestamp
  timestamp="$(date +"%Y%m%d_%H%M%S")"
  local launcher_stage="${SDPO_LOG_STAGE:-$stage_name}"
  local launcher_log_root="${SDPO_LOG_ROOT:-${PROJECT_ROOT}/logs/training/sdpo/${launcher_log_flavor}/${launcher_stage}}"
  local launcher_run_tag="${RUN_TAG:-${stage_name}_${DATASET}_${timestamp}}"
  local launcher_log_dir="${LAUNCHER_DIR:-${launcher_log_root}/${launcher_run_tag}/launcher}"
  mkdir -p "$launcher_log_dir"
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
      printf 'CUDA_VISIBLE_DEVICES=%q SDPO_PARALLEL_CHILD=1 MODELS= MODEL_SELECTOR=%q DATASET=%q NUM_GPUS_PER_NODE=%q GPU_ENV=%q bash %q ' \
        "$gpu_group" "$selector" "$DATASET" "$NUM_GPUS_PER_NODE" "$GPU_ENV" "$entry_script" | tee -a "$launcher_log"
      printf '%q ' "$@" | tee -a "$launcher_log"
      echo | tee -a "$launcher_log"
      continue
    fi

    env \
      CUDA_VISIBLE_DEVICES="$gpu_group" \
      SDPO_PARALLEL_CHILD=1 \
      MODELS= \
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
