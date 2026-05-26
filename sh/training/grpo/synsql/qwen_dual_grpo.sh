#!/bin/bash
set -euo pipefail

export GPU_LAUNCHER_MODE="${GPU_LAUNCHER_MODE:-local}"
export BAKA_CONDA_ENV="${BAKA_CONDA_ENV:-sqlr2}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"
export GRPO_DATASET="${GRPO_DATASET:-${DATASET:-synsql}}"
export DATASET="${DATASET:-${GRPO_DATASET}}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
cd "$PROJECT_ROOT"

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

GRPO_CONFIG_PATH="${PROJECT_ROOT}/src/config/grpo.yaml"
USER_GRPO_CHECKPOINT_PATH="${GRPO_CHECKPOINT_PATH:-}"
USER_GRPO_METRICS_LOG_DIR="${GRPO_METRICS_LOG_DIR:-}"
USER_GRPO_TRAIN_FILE="${GRPO_TRAIN_FILE:-}"
USER_GRPO_VAL_FILE="${GRPO_VAL_FILE:-}"
read_grpo_config() {
  python - "$GRPO_CONFIG_PATH" <<'PY'
import sys
import yaml

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    root = yaml.safe_load(f) or {}
cfg = root.get("grpo", {}) or {}

def get(path, default=""):
    cur = cfg
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur

def norm(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return ""
    if isinstance(v, list):
        return ",".join(str(item) for item in v)
    return str(v)

pairs = {
    "GRPO_GPU_GROUP": get("runtime.gpu_group"),
    "GRPO_NUM_GPUS_PER_JOB": get("runtime.num_gpus_per_job"),
    "GRPO_GPU_ENV": get("runtime.gpu_env"),
    "GRPO_PROJECT_NAME": get("runtime.project_name"),
    "GRPO_CHECKPOINT_PATH": get("runtime.checkpoint_path"),
    "GRPO_METRICS_LOG_DIR": get("runtime.metrics_log_dir"),
    "GRPO_TRAINING_LOG_DIR": get("runtime.training_log_dir"),
    "GRPO_WANDB_ROOT": get("runtime.wandb_root"),
    "GRPO_RAY_TEMP_ROOT": get("runtime.ray_temp_root"),
    "GRPO_CUDA_HOME": get("environment.cuda_home"),
    "GRPO_WANDB_MODE": get("environment.wandb_mode"),
    "GRPO_VLLM_WORKER_MULTIPROC_METHOD": get("environment.vllm_worker_multiproc_method"),
    "GRPO_VLLM_USE_CUDA_SYMMETRIC_MEMORY": get("environment.vllm_use_cuda_symmetric_memory"),
    "GRPO_VLLM_CONFIGURE_LOGGING": get("environment.vllm_configure_logging"),
    "GRPO_VLLM_ALLOW_RUNTIME_LORA_UPDATING": get("environment.vllm_allow_runtime_lora_updating"),
    "GRPO_TORCH_NCCL_AVOID_RECORD_STREAMS": get("environment.torch_nccl_avoid_record_streams"),
    "GRPO_NCCL_P2P_LEVEL": get("environment.nccl_p2p_level"),
    "GRPO_NCCL_IB_DISABLE": get("environment.nccl_ib_disable"),
    "GRPO_TORCH_COMPILE_DISABLE": get("environment.torch_compile_disable"),
    "GRPO_TRAIN_FILE": get("data.train_file"),
    "GRPO_VAL_FILE": get("data.val_file"),
    "GRPO_PROMPT_KEY": get("data.prompt_key"),
    "GRPO_DEFAULT_TRAIN_BATCH_SIZE": get("data.train_batch_size"),
    "GRPO_DEFAULT_VAL_BATCH_SIZE": get("data.val_batch_size"),
    "GRPO_DEFAULT_DATALOADER_NUM_WORKERS": get("data.dataloader_num_workers"),
    "GRPO_DEFAULT_MAX_PROMPT_LENGTH": get("data.max_prompt_length"),
    "GRPO_ADV_ESTIMATOR": get("algorithm.adv_estimator"),
    "GRPO_KL_CTRL_COEF": get("algorithm.kl_ctrl_coef"),
    "GRPO_LEARNING_RATE": get("actor.learning_rate"),
    "GRPO_DEFAULT_PPO_MINI_BATCH_SIZE": get("actor.ppo_mini_batch_size"),
    "GRPO_DEFAULT_PPO_MICRO_BATCH_SIZE_PER_GPU": get("actor.ppo_micro_batch_size_per_gpu"),
    "GRPO_USE_KL_LOSS": get("actor.use_kl_loss"),
    "GRPO_KL_LOSS_COEF": get("actor.kl_loss_coef"),
    "GRPO_KL_LOSS_TYPE": get("actor.kl_loss_type"),
    "GRPO_FSDP_MODEL_DTYPE": get("actor.fsdp_model_dtype"),
    "GRPO_FSDP_RESHARD_AFTER_FORWARD": get("actor.fsdp_reshard_after_forward"),
    "GRPO_FSDP_PARAM_OFFLOAD": get("actor.fsdp_param_offload"),
    "GRPO_FSDP_OPTIMIZER_OFFLOAD": get("actor.fsdp_optimizer_offload"),
    "GRPO_MODEL_USE_REMOVE_PADDING": get("model.use_remove_padding"),
    "GRPO_MODEL_ENABLE_GRADIENT_CHECKPOINTING": get("model.enable_gradient_checkpointing"),
    "GRPO_ROLLOUT_NAME": get("rollout.name"),
    "GRPO_ROLLOUT_DTYPE": get("rollout.dtype"),
    "GRPO_ROLLOUT_TP_SIZE": get("rollout.tensor_model_parallel_size"),
    "GRPO_ROLLOUT_GPU_MEMORY_UTILIZATION": get("rollout.gpu_memory_utilization"),
    "GRPO_ROLLOUT_MAX_MODEL_LEN": get("rollout.max_model_len"),
    "GRPO_ROLLOUT_MAX_NUM_BATCHED_TOKENS": get("rollout.max_num_batched_tokens"),
    "GRPO_ROLLOUT_MAX_NUM_SEQS": get("rollout.max_num_seqs"),
    "GRPO_ROLLOUT_N": get("rollout.n"),
    "GRPO_ROLLOUT_TEMPERATURE": get("rollout.temperature"),
    "GRPO_ROLLOUT_DISABLE_LOG_STATS": get("rollout.disable_log_stats"),
    "GRPO_ROLLOUT_ENABLE_CHUNKED_PREFILL": get("rollout.enable_chunked_prefill"),
    "GRPO_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE": get("rollout.log_prob_micro_batch_size"),
    "GRPO_ROLLOUT_AGENT_NUM_WORKERS": get("rollout.agent.num_workers"),
    "GRPO_REF_LOG_PROB_MICRO_BATCH_SIZE": get("ref.log_prob_micro_batch_size"),
    "GRPO_REF_FSDP_PARAM_OFFLOAD": get("ref.fsdp_param_offload"),
    "GRPO_REF_FSDP_RESHARD_AFTER_FORWARD": get("ref.fsdp_reshard_after_forward"),
    "GRPO_REF_FSDP_FORWARD_PREFETCH": get("ref.fsdp_forward_prefetch"),
    "GRPO_TRAINER_LOGGER": get("trainer.logger"),
    "GRPO_TRAINER_NNODES": get("trainer.nnodes"),
    "GRPO_TRAINER_VAL_BEFORE_TRAIN": get("trainer.val_before_train"),
    "GRPO_TRAINER_SAVE_FREQ": get("trainer.save_freq"),
    "GRPO_TRAINER_TEST_FREQ": get("trainer.test_freq"),
    "GRPO_TRAINER_TOTAL_EPOCHS": get("trainer.total_epochs"),
    "GRPO_TRAINER_CRITIC_WARMUP": get("trainer.critic_warmup"),
    "GRPO_TRAINER_USE_LEGACY_WORKER_IMPL": get("trainer.use_legacy_worker_impl"),
    "GRPO_RAY_ADDRESS": get("trainer.ray_address"),
    "GRPO_RAY_INCLUDE_DASHBOARD": get("trainer.ray_include_dashboard"),
    "GRPO_CUSTOM_REWARD_FUNCTION_NAME": get("reward.custom_reward_function_name"),
    "GRPO_CUSTOM_REWARD_FUNCTION_PATH": get("reward.custom_reward_function_path"),
    "GRPO_REWARD_MODEL_USE_REWARD_LOOP": get("reward.model_use_reward_loop"),
    "GRPO_REWARD_MODEL_REWARD_MANAGER": get("reward.model_reward_manager"),
    "GRPO_REWARD_MANAGER_NAME": get("reward.manager_name"),
    "GRPO_REWARD_MANAGER_SOURCE": get("reward.manager_source"),
    "GRPO_REWARD_NUM_PROCESSES": get("reward.num_processes"),
    "GRPO_SQLR1_REWARD_TIMEOUT_SECONDS": get("reward.sqlr1_timeout_seconds"),
    "GRPO_Q25_LABEL": get("jobs.qwen2_5_coder_3b.label"),
    "GRPO_Q25_GPU_GROUP": get("jobs.qwen2_5_coder_3b.gpu_group"),
    "GRPO_Q25_MODEL_ENV": get("jobs.qwen2_5_coder_3b.model_env"),
    "GRPO_Q25_RUN_ID": get("jobs.qwen2_5_coder_3b.run_id"),
    "GRPO_Q25_MAX_RESPONSE_LENGTH": get("jobs.qwen2_5_coder_3b.max_response_length"),
    "GRPO_Q25_ENABLE_THINKING": get("jobs.qwen2_5_coder_3b.enable_thinking"),
    "GRPO_Q34_LABEL": get("jobs.qwen3_4b.label"),
    "GRPO_Q34_GPU_GROUP": get("jobs.qwen3_4b.gpu_group"),
    "GRPO_Q34_MODEL_ENV": get("jobs.qwen3_4b.model_env"),
    "GRPO_Q34_RUN_ID": get("jobs.qwen3_4b.run_id"),
    "GRPO_Q34_MAX_RESPONSE_LENGTH": get("jobs.qwen3_4b.max_response_length"),
    "GRPO_Q34_ENABLE_THINKING": get("jobs.qwen3_4b.enable_thinking"),
}
for key, value in pairs.items():
    print(f'if [ -z "${{{key}:-}}" ]; then export {key}={norm(value)!r}; fi')
PY
}

eval "$(read_grpo_config)"

GRPO_DATASET="${GRPO_DATASET:-${DATASET:-bird}}"
case "$GRPO_DATASET" in
  bird|synsql|spider)
    ;;
  *)
    echo "Unsupported GRPO_DATASET=${GRPO_DATASET}; expected bird, synsql, or spider." >&2
    exit 1
    ;;
esac
if [ -z "$USER_GRPO_TRAIN_FILE" ]; then
  GRPO_TRAIN_FILE="data/training/${GRPO_DATASET}/train.parquet"
fi
if [ -z "$USER_GRPO_VAL_FILE" ]; then
  GRPO_VAL_FILE="data/training/${GRPO_DATASET}/val.parquet"
fi
export GRPO_DATASET GRPO_TRAIN_FILE GRPO_VAL_FILE

GRPO_CHECKPOINT_BASE="${USER_GRPO_CHECKPOINT_PATH:-${GRPO_CHECKPOINT_PATH:-checkpoints/training/grpo/full}}"
if [ "$GRPO_CHECKPOINT_BASE" = "checkpoints" ]; then
  GRPO_CHECKPOINT_BASE="checkpoints/training/grpo/full"
fi
case "${GRPO_CHECKPOINT_BASE%/}" in
  */"${GRPO_DATASET}") GRPO_CHECKPOINT_ROOT="${GRPO_CHECKPOINT_BASE%/}" ;;
  *) GRPO_CHECKPOINT_ROOT="${GRPO_CHECKPOINT_BASE%/}/${GRPO_DATASET}" ;;
esac

GRPO_METRICS_BASE="${USER_GRPO_METRICS_LOG_DIR:-${GRPO_METRICS_LOG_DIR:-logs/metrics/grpo/full}}"
if [ "$GRPO_METRICS_BASE" = "logs/metrics" ]; then
  GRPO_METRICS_BASE="logs/metrics/grpo/full"
fi
case "${GRPO_METRICS_BASE%/}" in
  */"${GRPO_DATASET}") GRPO_METRICS_ROOT="${GRPO_METRICS_BASE%/}" ;;
  *) GRPO_METRICS_ROOT="${GRPO_METRICS_BASE%/}/${GRPO_DATASET}" ;;
esac
export GRPO_CHECKPOINT_ROOT GRPO_METRICS_ROOT

if [[ "${GRPO_Q25_RUN_ID:-BASE}" != *"${GRPO_DATASET}"* ]]; then
  GRPO_Q25_RUN_ID="${GRPO_Q25_RUN_ID:-BASE}-${GRPO_DATASET}"
fi
if [[ "${GRPO_Q34_RUN_ID:-Gen-Start0}" != *"${GRPO_DATASET}"* ]]; then
  GRPO_Q34_RUN_ID="${GRPO_Q34_RUN_ID:-Gen-Start0}-${GRPO_DATASET}"
fi
export GRPO_Q25_RUN_ID GRPO_Q34_RUN_ID

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_MODE="${GRPO_WANDB_MODE:-${WANDB_MODE:-offline}}"
export CUDA_HOME="${GRPO_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda-12.8}}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD="${GRPO_VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export VLLM_USE_CUDA_SYMMETRIC_MEMORY="${GRPO_VLLM_USE_CUDA_SYMMETRIC_MEMORY:-0}"
export VLLM_CONFIGURE_LOGGING="${GRPO_VLLM_CONFIGURE_LOGGING:-0}"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING="${GRPO_VLLM_ALLOW_RUNTIME_LORA_UPDATING:-0}"
export TORCH_NCCL_AVOID_RECORD_STREAMS="${GRPO_TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
export NCCL_P2P_LEVEL="${GRPO_NCCL_P2P_LEVEL:-${NCCL_P2P_LEVEL:-NVL}}"
export NCCL_IB_DISABLE="${GRPO_NCCL_IB_DISABLE:-${NCCL_IB_DISABLE:-1}}"
export TORCH_COMPILE_DISABLE="${GRPO_TORCH_COMPILE_DISABLE:-${TORCH_COMPILE_DISABLE:-1}}"
export SQLR1_REWARD_TIMEOUT_SECONDS="${GRPO_SQLR1_REWARD_TIMEOUT_SECONDS:-${SQLR1_REWARD_TIMEOUT_SECONDS:-30}}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"

GPU_GROUP="${GRPO_GPU_GROUP:-${SDPO_GPU_GROUP:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}}"
IFS=',' read -ra GPU_ARRAY <<< "$GPU_GROUP"

GRPO_JOBS="${GRPO_JOBS:-both}"
RUN_Q25=0
RUN_Q34=0
REQUIRED_GPUS=8
case "$GRPO_JOBS" in
  both|dual|all)
    RUN_Q25=1
    RUN_Q34=1
    REQUIRED_GPUS=8
    ;;
  q25|qwen25|qwen2.5-coder-3b|qwen2_5_coder_3b)
    RUN_Q25=1
    REQUIRED_GPUS=4
    ;;
  q34|qwen34|qwen3-4b|qwen3_4b)
    RUN_Q34=1
    REQUIRED_GPUS=4
    ;;
  *)
    echo "Unsupported GRPO_JOBS=${GRPO_JOBS}; expected both, q25, or q34." >&2
    exit 1
    ;;
esac

if [ "${#GPU_ARRAY[@]}" -lt "$REQUIRED_GPUS" ]; then
  echo "qwen_dual_grpo.sh expects ${REQUIRED_GPUS} GPUs for GRPO_JOBS=${GRPO_JOBS}; got GRPO_GPU_GROUP=${GPU_GROUP}" >&2
  exit 1
fi

if [ "$RUN_Q25" = "1" ] && [ "$RUN_Q34" = "1" ]; then
  Q25_GPU_GROUP="${Q25_GPU_GROUP:-${GRPO_Q25_GPU_GROUP:-${GPU_ARRAY[0]},${GPU_ARRAY[1]},${GPU_ARRAY[2]},${GPU_ARRAY[3]}}}"
  Q34_GPU_GROUP="${Q34_GPU_GROUP:-${GRPO_Q34_GPU_GROUP:-${GPU_ARRAY[4]},${GPU_ARRAY[5]},${GPU_ARRAY[6]},${GPU_ARRAY[7]}}}"
else
  Q25_GPU_GROUP="${Q25_GPU_GROUP:-${GPU_ARRAY[0]},${GPU_ARRAY[1]},${GPU_ARRAY[2]},${GPU_ARRAY[3]}}"
  Q34_GPU_GROUP="${Q34_GPU_GROUP:-${GPU_ARRAY[0]},${GPU_ARRAY[1]},${GPU_ARRAY[2]},${GPU_ARRAY[3]}}"
fi

pids=()
labels=()
logs=()

launch_job() {
  local label="$1"
  local gpu_group="$2"
  local model_env="$3"
  local project_name="$4"
  local run_id="$5"
  local train_batch_size="$6"
  local val_batch_size="$7"
  local max_response_length="$8"
  local ppo_mini_batch_size="$9"
  local ppo_micro_batch_size="${10}"
  local enable_thinking="${11}"
  shift 11
  local extra_args=("$@")

  local algo="GRPO"
  local gpu_env="${GRPO_GPU_ENV:-4GPU}"
  local experiment_name="${gpu_env}-${model_env}-${algo}-${run_id}"
  local checkpoint_dir="${GRPO_CHECKPOINT_ROOT}/${experiment_name}"
  local wandb_dir="${GRPO_WANDB_ROOT:-wandb}/${experiment_name}"
  local metrics_dir="${GRPO_METRICS_ROOT}/${experiment_name}"
  local main_log_dir="${GRPO_TRAINING_LOG_DIR:-logs/training/grpo/full}/${GRPO_DATASET}/${model_env}"
  local log_file="${main_log_dir}/${algo}_${TIMESTAMP}.log"
  local ray_temp_root="${GRPO_RAY_TEMP_ROOT:-/tmp/tts2_ray}"
  ray_temp_root="${ray_temp_root%/}"
  local ray_label="${label//[!A-Za-z0-9]/}"
  ray_label="${ray_label:0:10}"
  ray_label="${ray_label:-job}"
  # Ray appends a long session/socket suffix; keep this base short for AF_UNIX.
  local ray_temp_dir="${ray_temp_root}/g_${ray_label}_$$"

  mkdir -p "$checkpoint_dir" "$wandb_dir" "$metrics_dir" "$main_log_dir" "$ray_temp_dir"
  local command=(
    python
    -m
    verl.trainer.main_ppo
    hydra.run.dir=.
    hydra.output_subdir=null
    trainer.use_legacy_worker_impl="${GRPO_TRAINER_USE_LEGACY_WORKER_IMPL:-enable}"
    ++ray_kwargs.ray_init.address="${GRPO_RAY_ADDRESS:-local}"
    ++ray_kwargs.ray_init.include_dashboard="${GRPO_RAY_INCLUDE_DASHBOARD:-False}"
    ++ray_kwargs.ray_init._temp_dir="$ray_temp_dir"
    ++ray_kwargs.ray_init.num_gpus=4
    algorithm.adv_estimator="${GRPO_ADV_ESTIMATOR:-grpo}"
    data.train_files="${GRPO_TRAIN_FILE:-data/training/${GRPO_DATASET}/train.parquet}"
    data.val_files="${GRPO_VAL_FILE:-data/training/${GRPO_DATASET}/val.parquet}"
    data.prompt_key="${GRPO_PROMPT_KEY:-prompt_elicit}"
    data.train_batch_size="${train_batch_size}"
    data.val_batch_size="${GRPO_DEFAULT_VAL_BATCH_SIZE:-${val_batch_size}}"
    data.dataloader_num_workers="${GRPO_DEFAULT_DATALOADER_NUM_WORKERS:-32}"
    data.max_prompt_length="${GRPO_DEFAULT_MAX_PROMPT_LENGTH:-4096}"
    data.max_response_length="${max_response_length}"
    actor_rollout_ref.model.path="models/${model_env}"
    actor_rollout_ref.model.use_remove_padding="${GRPO_MODEL_USE_REMOVE_PADDING:-True}"
    actor_rollout_ref.model.enable_gradient_checkpointing="${GRPO_MODEL_ENABLE_GRADIENT_CHECKPOINTING:-True}"
    actor_rollout_ref.actor.ppo_mini_batch_size="${ppo_mini_batch_size}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${ppo_micro_batch_size}"
    actor_rollout_ref.actor.optim.lr="${GRPO_LEARNING_RATE:-2e-6}"
    actor_rollout_ref.actor.use_kl_loss="${GRPO_USE_KL_LOSS:-True}"
    actor_rollout_ref.actor.kl_loss_coef="${GRPO_KL_LOSS_COEF:-0.001}"
    actor_rollout_ref.actor.kl_loss_type="${GRPO_KL_LOSS_TYPE:-low_var_kl}"
    algorithm.kl_ctrl.kl_coef="${GRPO_KL_CTRL_COEF:-0.001}"
    trainer.critic_warmup="${GRPO_TRAINER_CRITIC_WARMUP:-0}"
    actor_rollout_ref.actor.fsdp_config.model_dtype="${GRPO_FSDP_MODEL_DTYPE:-bfloat16}"
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward="${GRPO_FSDP_RESHARD_AFTER_FORWARD:-False}"
    actor_rollout_ref.actor.fsdp_config.param_offload="${GRPO_FSDP_PARAM_OFFLOAD:-False}"
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${GRPO_FSDP_OPTIMIZER_OFFLOAD:-False}"
    actor_rollout_ref.rollout.name="${GRPO_ROLLOUT_NAME:-vllm}"
    actor_rollout_ref.rollout.dtype="${GRPO_ROLLOUT_DTYPE:-bfloat16}"
    actor_rollout_ref.rollout.tensor_model_parallel_size="${GRPO_ROLLOUT_TP_SIZE:-1}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${GRPO_ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}"
    actor_rollout_ref.rollout.max_model_len="${GRPO_ROLLOUT_MAX_MODEL_LEN:-32768}"
    actor_rollout_ref.rollout.max_num_batched_tokens="${GRPO_ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}"
    actor_rollout_ref.rollout.max_num_seqs="${GRPO_ROLLOUT_MAX_NUM_SEQS:-512}"
    actor_rollout_ref.rollout.n="${GRPO_ROLLOUT_N:-4}"
    actor_rollout_ref.rollout.temperature="${GRPO_ROLLOUT_TEMPERATURE:-1.1}"
    actor_rollout_ref.rollout.disable_log_stats="${GRPO_ROLLOUT_DISABLE_LOG_STATS:-False}"
    actor_rollout_ref.rollout.enable_chunked_prefill="${GRPO_ROLLOUT_ENABLE_CHUNKED_PREFILL:-True}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size="${GRPO_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE:-4}"
    actor_rollout_ref.rollout.agent.num_workers="${GRPO_ROLLOUT_AGENT_NUM_WORKERS:-32}"
    actor_rollout_ref.ref.log_prob_micro_batch_size="${GRPO_REF_LOG_PROB_MICRO_BATCH_SIZE:-4}"
    actor_rollout_ref.ref.fsdp_config.param_offload="${GRPO_REF_FSDP_PARAM_OFFLOAD:-False}"
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward="${GRPO_REF_FSDP_RESHARD_AFTER_FORWARD:-False}"
    actor_rollout_ref.ref.fsdp_config.forward_prefetch="${GRPO_REF_FSDP_FORWARD_PREFETCH:-True}"
    "trainer.logger=['wandb','file']"
    trainer.project_name="${project_name}"
    trainer.experiment_name="${experiment_name}"
    trainer.n_gpus_per_node=4
    trainer.nnodes="${GRPO_TRAINER_NNODES:-1}"
    trainer.default_local_dir="${checkpoint_dir}"
    trainer.default_hdfs_dir=null
    trainer.val_before_train="${GRPO_TRAINER_VAL_BEFORE_TRAIN:-False}"
    trainer.save_freq="${GRPO_TRAINER_SAVE_FREQ:-100}"
    trainer.test_freq="${GRPO_TRAINER_TEST_FREQ:-200}"
    trainer.total_epochs="${GRPO_TRAINER_TOTAL_EPOCHS:-5}"
    custom_reward_function.name="${GRPO_CUSTOM_REWARD_FUNCTION_NAME:-compute_score}"
    custom_reward_function.path="${GRPO_CUSTOM_REWARD_FUNCTION_PATH:-pkg://trainer.rewards.grpo_exec}"
    reward_model.use_reward_loop="${GRPO_REWARD_MODEL_USE_REWARD_LOOP:-False}"
    reward_model.reward_manager="${GRPO_REWARD_MODEL_REWARD_MANAGER:-prime}"
    ++reward_model.reward_kwargs.num_processes="${GRPO_REWARD_NUM_PROCESSES:-64}"
    reward_manager.name="${GRPO_REWARD_MANAGER_NAME:-prime}"
    reward_manager.source="${GRPO_REWARD_MANAGER_SOURCE:-register}"
    "${extra_args[@]}"
  )
  if [ -n "$enable_thinking" ]; then
    command+=(++data.apply_chat_template_kwargs.enable_thinking="$enable_thinking")
  fi
  local env_args=(
    CUDA_VISIBLE_DEVICES="$gpu_group"
    GPU_ENV="$gpu_env"
    MODEL_ENV="$model_env"
    PROJECT_NAME="$project_name"
    MODEL_PATH="models/${model_env}"
    EXPERIMENT_NAME="$experiment_name"
    VERL_FILE_LOGGER_PATH="${metrics_dir}/${TIMESTAMP}.jsonl"
    WANDB_DIR="$wandb_dir"
    SQLR1_REWARD_TIMEOUT_SECONDS="$SQLR1_REWARD_TIMEOUT_SECONDS"
  )

  echo "========================================================================"
  echo "${label} | ${gpu_group} | ${model_env}"
  echo "  dataset: ${GRPO_DATASET}"
  echo "  project: ${project_name}"
  echo "  experiment: ${experiment_name}"
  echo "  train batch: ${train_batch_size} | mini: ${ppo_mini_batch_size} | micro: ${ppo_micro_batch_size}"
  echo "  response length: ${max_response_length}"
  if [ -n "$enable_thinking" ]; then
    echo "  enable thinking: ${enable_thinking}"
  fi
  echo "========================================================================"

  if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '[%s] ' "$label"
    printf '%q ' env "${env_args[@]}" "${command[@]}"
    printf '> %q 2>&1 &\n' "$log_file"
    return 0
  fi

  echo "[${label}] starting... log=${log_file}"
  env "${env_args[@]}" "${command[@]}" > "$log_file" 2>&1 &

  local pid="$!"
  pids+=("$pid")
  labels+=("$label")
  logs+=("$log_file")
  echo "[${label}] PID=${pid}"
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

if [ "$RUN_Q25" = "1" ]; then
  launch_job \
    "${GRPO_Q25_LABEL:-qwen2.5-coder-3b}" \
    "$Q25_GPU_GROUP" \
    "${GRPO_Q25_MODEL_ENV:-qwen2.5-coder-3b}" \
    "${GRPO_PROJECT_NAME:-TTS2}" \
    "${GRPO_Q25_RUN_ID:-BASE}" \
    "${GRPO_DEFAULT_TRAIN_BATCH_SIZE:-96}" \
    "${GRPO_DEFAULT_VAL_BATCH_SIZE:-96}" \
    "${GRPO_Q25_MAX_RESPONSE_LENGTH:-2048}" \
    "${GRPO_DEFAULT_PPO_MINI_BATCH_SIZE:-48}" \
    "${GRPO_DEFAULT_PPO_MICRO_BATCH_SIZE_PER_GPU:-2}" \
    "${GRPO_Q25_ENABLE_THINKING:-}" \
    "${EXTRA_ARGS[@]}"
fi

if [ "$RUN_Q34" = "1" ]; then
  launch_job \
    "${GRPO_Q34_LABEL:-qwen3-4b}" \
    "$Q34_GPU_GROUP" \
    "${GRPO_Q34_MODEL_ENV:-qwen3-4b}" \
    "${GRPO_PROJECT_NAME:-TTS2}" \
    "${GRPO_Q34_RUN_ID:-Gen-Start0}" \
    "${GRPO_DEFAULT_TRAIN_BATCH_SIZE:-96}" \
    "${GRPO_DEFAULT_VAL_BATCH_SIZE:-96}" \
    "${GRPO_Q34_MAX_RESPONSE_LENGTH:-2048}" \
    "${GRPO_DEFAULT_PPO_MINI_BATCH_SIZE:-48}" \
    "${GRPO_DEFAULT_PPO_MICRO_BATCH_SIZE_PER_GPU:-2}" \
    "${GRPO_Q34_ENABLE_THINKING:-false}" \
    "${EXTRA_ARGS[@]}"
fi

if [ "${DRY_RUN:-0}" != "1" ]; then
  wait_for_jobs
  echo "GRPO launch completed!"
else
  echo "GRPO dry-run complete."
fi
