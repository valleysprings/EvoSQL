#!/bin/bash
set -euo pipefail

SDPO_VERL_ROOT=${SDPO_VERL_ROOT:-/mnt/shared-storage-user/zhoujiawei/SDPO}
if [ ! -d "$SDPO_VERL_ROOT/verl" ]; then
  echo "SDPO_VERL_ROOT does not contain verl/: $SDPO_VERL_ROOT" >&2
  exit 1
fi

export PYTHONPATH="$SDPO_VERL_ROOT:$PWD/src:${PYTHONPATH:-}"
export WANDB_MODE=${WANDB_MODE:-offline}
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
export VLLM_USE_CUDA_SYMMETRIC_MEMORY=${VLLM_USE_CUDA_SYMMETRIC_MEMORY:-0}
export VLLM_CONFIGURE_LOGGING=${VLLM_CONFIGURE_LOGGING:-0}
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=${VLLM_ALLOW_RUNTIME_LORA_UPDATING:-0}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export TORCH_COMPILE_DISABLE=${TORCH_COMPILE_DISABLE:-1}

PYTHON_BIN=${PYTHON_BIN:-python}
MODEL_ENV=${MODEL_ENV:-qwen3-4b}
DATASET=${DATASET:-synsql}
MODEL_PATH=${MODEL_PATH:-models/$MODEL_ENV}
DATA_DIR_PATH=${DATA_DIR_PATH:-data/multi_turn/generator/sdpo/seed/$DATASET}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/multi_turn/generator/sdpo/two_stage/stage2_gt/$DATASET/$MODEL_ENV}
RUN_ID=${RUN_ID:-SDPO-Stage2-GT-$DATASET}
GPU_ENV=${GPU_ENV:-8GPU}
PROJECT_NAME=${PROJECT_NAME:-TTS2-SDPO}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-$GPU_ENV-$MODEL_ENV-$RUN_ID}
LOG_DIR=${LOG_DIR:-logs/training/$MODEL_ENV}
TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR_PATH/train.parquet}
EVAL_FILE=${EVAL_FILE:-$DATA_DIR_PATH/val.parquet}
SEED=${SEED:-42}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-128}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-4096}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-8}
LEARNING_RATE=${LEARNING_RATE:-1e-5}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-10}
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:-200}
ROLLOUT_N=${ROLLOUT_N:-8}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1.0}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}
ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-1}
LOG_PROB_MICRO_BATCH_SIZE=${LOG_PROB_MICRO_BATCH_SIZE:-48}
FSDP_MODEL_DTYPE=${FSDP_MODEL_DTYPE:-bfloat16}
USE_DYNAMIC_BSZ=${USE_DYNAMIC_BSZ:-False}
SELF_DISTILLATION_TOPK=${SELF_DISTILLATION_TOPK:-100}
SELF_DISTILLATION_ADD_TAIL=${SELF_DISTILLATION_ADD_TAIL:-True}
SELF_DISTILLATION_ALPHA=${SELF_DISTILLATION_ALPHA:-0.0}
SELF_DISTILLATION_IS_CLIP=${SELF_DISTILLATION_IS_CLIP:-2.0}
SELF_DISTILLATION_MAX_REPROMPT_LEN=${SELF_DISTILLATION_MAX_REPROMPT_LEN:-10240}
SELF_DISTILLATION_TEACHER_REG=${SELF_DISTILLATION_TEACHER_REG:-ema}
SELF_DISTILLATION_TEACHER_UPDATE_RATE=${SELF_DISTILLATION_TEACHER_UPDATE_RATE:-0.05}
ROLLOUT_IS_MODE=${ROLLOUT_IS_MODE:-token}
ROLLOUT_IS_THRESHOLD=${ROLLOUT_IS_THRESHOLD:-2.0}
REWARD_MANAGER_NUM_PROCESSES=${REWARD_MANAGER_NUM_PROCESSES:-64}
RESUME_CKPT=${RESUME_CKPT:-}
NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-8}
NNODES=${NNODES:-1}
RUN_ASYNC=${RUN_ASYNC:-1}
AUTO_BUILD_SEED_DATASET=${AUTO_BUILD_SEED_DATASET:-1}
FORCE_REBUILD_SEED_DATASET=${FORCE_REBUILD_SEED_DATASET:-0}

ensure_seed_dataset() {
  local needs_build=0
  if [ "$FORCE_REBUILD_SEED_DATASET" = "1" ]; then
    needs_build=1
  elif [ ! -f "$TRAIN_FILE" ] || [ ! -f "$EVAL_FILE" ]; then
    needs_build=1
  fi

  if [ "$needs_build" = "0" ]; then
    return 0
  fi
  if [ "$AUTO_BUILD_SEED_DATASET" != "1" ]; then
    echo "Seed dataset is missing and AUTO_BUILD_SEED_DATASET=0: $TRAIN_FILE / $EVAL_FILE" >&2
    exit 1
  fi

  echo "Building SDPO seed dataset under $DATA_DIR_PATH"
  OUTPUT_DIR="$DATA_DIR_PATH" \
  DATASET="$DATASET" \
  SEED="$SEED" \
  bash sh/multi_turn/training/generator/pipeline/build_sdpo_seed_dataset.sh
}

compute_agent_loop_workers() {
  local effective_batch=$((TRAIN_BATCH_SIZE * ROLLOUT_N))
  local max_workers=${AGENT_LOOP_MAX_WORKERS:-8}
  local upper_bound=$max_workers
  if [ "$effective_batch" -lt "$upper_bound" ]; then
    upper_bound=$effective_batch
  fi
  if [ "$upper_bound" -lt 1 ]; then
    upper_bound=1
  fi

  local candidate
  for ((candidate=upper_bound; candidate>=1; candidate--)); do
    if [ $((effective_batch % candidate)) -eq 0 ]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  printf '1\n'
}

AGENT_LOOP_NUM_WORKERS=${AGENT_LOOP_NUM_WORKERS:-$(compute_agent_loop_workers)}

ensure_seed_dataset

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MAIN_LOG="$LOG_DIR/SDPO_STAGE2_GT_${TIMESTAMP}.log"
export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-$LOG_DIR/$EXPERIMENT_NAME.jsonl}

COMMON_ARGS=(
  hydra.run.dir=.
  hydra.output_subdir=null
  trainer.use_legacy_worker_impl=enable
  algorithm.adv_estimator=grpo
  algorithm.norm_adv_by_std_in_grpo=False
  algorithm.rollout_correction.rollout_is=$ROLLOUT_IS_MODE
  algorithm.rollout_correction.rollout_is_threshold=$ROLLOUT_IS_THRESHOLD
  data.train_files=$TRAIN_FILE
  data.val_files=$EVAL_FILE
  data.prompt_key=prompt_stage2
  data.train_batch_size=$TRAIN_BATCH_SIZE
  data.val_batch_size=$VAL_BATCH_SIZE
  data.dataloader_num_workers=$DATALOADER_NUM_WORKERS
  data.max_prompt_length=$MAX_PROMPT_LENGTH
  data.max_response_length=$MAX_RESPONSE_LENGTH
  actor_rollout_ref.model.path=$MODEL_PATH
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.use_dynamic_bsz=$USE_DYNAMIC_BSZ
  actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU
  actor_rollout_ref.actor.optim.lr=$LEARNING_RATE
  actor_rollout_ref.actor.use_kl_loss=False
  actor_rollout_ref.actor.policy_loss.loss_mode=sdpo
  actor_rollout_ref.actor.self_distillation.full_logit_distillation=True
  ++actor_rollout_ref.actor.self_distillation.condition_sources=[ground_truth,external_critic]
  ++actor_rollout_ref.actor.self_distillation.condition_source_paths.ground_truth=extra_info.stage2_teacher_gt_block
  ++actor_rollout_ref.actor.self_distillation.condition_source_paths.external_critic=extra_info.stage2_teacher_gt_exec_block
  "++actor_rollout_ref.actor.self_distillation.ground_truth_template='{ground_truth}'"
  "++actor_rollout_ref.actor.self_distillation.external_critic_template='{external_critic_feedback}'"
  "++actor_rollout_ref.actor.self_distillation.condition_prompt_template='{prompt}{condition_sections}'"
  actor_rollout_ref.actor.self_distillation.include_environment_feedback=False
  actor_rollout_ref.actor.self_distillation.environment_feedback_only_without_solution=False
  actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=False
  actor_rollout_ref.actor.self_distillation.remove_thinking_from_demonstration=False
  actor_rollout_ref.actor.self_distillation.distillation_topk=$SELF_DISTILLATION_TOPK
  actor_rollout_ref.actor.self_distillation.distillation_add_tail=$SELF_DISTILLATION_ADD_TAIL
  actor_rollout_ref.actor.self_distillation.alpha=$SELF_DISTILLATION_ALPHA
  actor_rollout_ref.actor.self_distillation.is_clip=$SELF_DISTILLATION_IS_CLIP
  actor_rollout_ref.actor.self_distillation.max_reprompt_len=$SELF_DISTILLATION_MAX_REPROMPT_LEN
  actor_rollout_ref.actor.self_distillation.teacher_regularization=$SELF_DISTILLATION_TEACHER_REG
  actor_rollout_ref.actor.self_distillation.teacher_update_rate=$SELF_DISTILLATION_TEACHER_UPDATE_RATE
  actor_rollout_ref.actor.fsdp_config.model_dtype=$FSDP_MODEL_DTYPE
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=False
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.dtype=bfloat16
  actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP_SIZE
  actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION
  actor_rollout_ref.rollout.agent.num_workers=$AGENT_LOOP_NUM_WORKERS
  actor_rollout_ref.rollout.n=$ROLLOUT_N
  actor_rollout_ref.rollout.temperature=$ROLLOUT_TEMPERATURE
  actor_rollout_ref.rollout.calculate_log_probs=True
  actor_rollout_ref.rollout.disable_log_stats=False
  actor_rollout_ref.rollout.enable_chunked_prefill=True
  actor_rollout_ref.rollout.log_prob_micro_batch_size=$LOG_PROB_MICRO_BATCH_SIZE
  actor_rollout_ref.ref.log_prob_micro_batch_size=$LOG_PROB_MICRO_BATCH_SIZE
  trainer.project_name=$PROJECT_NAME
  trainer.experiment_name=$EXPERIMENT_NAME
  trainer.logger=['wandb','file']
  trainer.n_gpus_per_node=$NUM_GPUS_PER_NODE
  trainer.nnodes=$NNODES
  trainer.default_local_dir=$OUTPUT_DIR
  trainer.default_hdfs_dir=null
  ++trainer.seed=$SEED
  trainer.val_before_train=False
  trainer.save_freq=$SAVE_FREQ
  trainer.test_freq=$TEST_FREQ
  trainer.total_epochs=$TOTAL_EPOCHS
  trainer.critic_warmup=0
  reward_manager.source=importlib
  reward_manager.name=SDPOInfoRewardManager
  reward_manager.module.path=src/trainer/reward_managers/sdpo_info.py
  reward_model.use_reward_loop=False
  ++reward_model.reward_kwargs.num_processes=$REWARD_MANAGER_NUM_PROCESSES
  custom_reward_function.name=compute_score
  custom_reward_function.path=pkg://trainer.rewards.sdpo_noop
)

if [ -n "$RESUME_CKPT" ]; then
  COMMON_ARGS+=(
    trainer.resume_training=True
    trainer.resume_from_checkpoint=$RESUME_CKPT
  )
fi

if [ "$RUN_ASYNC" = "1" ]; then
  "$PYTHON_BIN" -m verl.trainer.main_ppo "${COMMON_ARGS[@]}" "$@" >> "$MAIN_LOG" 2>&1 &
  echo "Launched stage2 gt SDPO in background. Log: $MAIN_LOG"
  echo "PID: $!"
else
  "$PYTHON_BIN" -m verl.trainer.main_ppo "${COMMON_ARGS[@]}" "$@" 2>&1 | tee "$MAIN_LOG"
fi
