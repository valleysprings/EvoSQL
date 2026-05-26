#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

run_single_model() {
  local selector="$1"
  shift

  local stage_name="${SDPO_STAGE1_STAGE_NAME:-stage1}"
  local stage_role="${SDPO_STAGE1_STAGE_ROLE:-deduction}"
  local default_output_dir_name="${SDPO_STAGE1_OUTPUT_DIR_NAME:-stage1_deduction}"
  local default_run_id_prefix="${SDPO_STAGE1_RUN_ID_PREFIX:-SDPO-Stage1-Deduction}"
  local default_main_log_prefix="${SDPO_STAGE1_MAIN_LOG_PREFIX:-SDPO_STAGE1_DEDUCTION}"
  local default_rollout_suffix="${SDPO_STAGE1_ROLLOUT_SUFFIX:-stage1_deduction}"
  local default_ray_stage_tag="${SDPO_STAGE1_RAY_STAGE_TAG:-s1}"
  local default_prompt_key="${SDPO_STAGE1_PROMPT_KEY:-prompt_deduction}"
  local default_teacher_signal="${SDPO_STAGE1_TEACHER_SIGNAL:-privileged execution output e^d}"
  local default_reward_function_name="${SDPO_STAGE1_CUSTOM_REWARD_FUNCTION_NAME:-compute_score}"
  local default_reward_function_path="${SDPO_STAGE1_CUSTOM_REWARD_FUNCTION_PATH:-pkg://trainer.rewards.sdpo_gt_exec}"

  export SDPO_STAGE_NAME="$stage_name"
  export SDPO_STAGE_ROLE="$stage_role"
  SDPO_LOG_STAGE="${SDPO_LOG_STAGE:-$stage_role}"
  export SDPO_LOG_STAGE
  prepare_run_context "$selector"

  local output_dir="${OUTPUT_DIR:-$SDPO_CHECKPOINT_ROOT/$DATASET/$default_output_dir_name/$MODEL_ENV}"
  local run_id="${RUN_ID:-$default_run_id_prefix-$DATASET}"
  local experiment_name="${EXPERIMENT_NAME:-$GPU_ENV-$MODEL_ENV-$run_id}"
  local log_dir="${LOG_DIR:-${SDPO_LOG_ROOT:-$PROJECT_ROOT/logs/training/sdpo/$SDPO_CHECKPOINT_FLAVOR}/$DATASET/$MODEL_ENV}"
  local prompt_key="${SDPO_STAGE_PROMPT_KEY:-$default_prompt_key}"
  local teacher_signal="${SDPO_STAGE_TEACHER_SIGNAL:-$default_teacher_signal}"
  local reward_function_name="${SDPO_STAGE_CUSTOM_REWARD_FUNCTION_NAME:-$default_reward_function_name}"
  local reward_function_path="${SDPO_STAGE_CUSTOM_REWARD_FUNCTION_PATH:-$default_reward_function_path}"
  local tokenizer_path="$MODEL_PATH"
  if [ -d "${MODEL_PATH}/huggingface" ]; then
    tokenizer_path="${MODEL_PATH}/huggingface"
  fi
  if [ -f "${MODEL_PATH}/tokenizer.json" ] || [ -f "${MODEL_PATH}/vocab.json" ]; then
    tokenizer_path="$MODEL_PATH"
  fi
  echo "========================================================================"
  echo "Stage1 SDPO (${stage_role}: query -> execution result) | model=${MODEL_ENV} | dataset=${DATASET}"
  echo "Student prompt: ${prompt_key}"
  echo "Teacher-only signal: ${teacher_signal}"
  echo "Profile: model=${MODEL_SELECTOR} lora_profile=${LORA_PROFILE:-none} throughput_profile=${SDPO_THROUGHPUT_PROFILE:-none} train_batch=${TRAIN_BATCH_SIZE} rollout_n=${ROLLOUT_N} ppo_mini=${PPO_MINI_BATCH_SIZE} ppo_micro=${PPO_MICRO_BATCH_SIZE_PER_GPU} rollout_mem=${ROLLOUT_GPU_MEMORY_UTILIZATION} batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS} max_seqs=${ROLLOUT_MAX_NUM_SEQS} thinking=${ENABLE_THINKING:-model-default} lora=${LORA_RANK}/${LORA_ALPHA} activation_offload=${ENABLE_ACTIVATION_OFFLOAD} actor_offload=${ACTOR_FSDP_PARAM_OFFLOAD}/${ACTOR_FSDP_OPTIMIZER_OFFLOAD} ref_offload=${REF_FSDP_PARAM_OFFLOAD}"
  echo "========================================================================"

  if [ "$DELAY" -gt 0 ] 2>/dev/null; then
    sleep "$DELAY"
  fi

  mkdir -p "$output_dir" "$log_dir"
	  local timestamp
	  timestamp=$(date +"%Y%m%d_%H%M%S")
	  local main_log="${log_dir}/${default_main_log_prefix}_${timestamp}.log"
	  local rollout_data_dir="${ROLLOUT_DATA_DIR:-$log_dir/llm/${timestamp}_${default_rollout_suffix}}"
	  local ray_model_tag
	  ray_model_tag="$(short_model_tag "$MODEL_ENV")"
	  local ray_time_tag="${timestamp##*_}"
	  local ray_temp_dir="${RAY_TEMP_DIR:-/tmp/tts2_ray/rs_${ray_model_tag}_${default_ray_stage_tag}_${ray_time_tag}_$$}"
	  export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-$log_dir/$experiment_name.jsonl}
	  mkdir -p "$rollout_data_dir" "$ray_temp_dir"
	  echo "Ray: include_dashboard=false temp_dir=${ray_temp_dir}"

  local common_args=(
    python
    -m
    verl.trainer.main_ppo
    hydra.run.dir=.
    hydra.output_subdir=null
		    trainer.use_legacy_worker_impl=enable
		    ++ray_kwargs.ray_init.address=local
		    ++ray_kwargs.ray_init.include_dashboard=False
	    ++ray_kwargs.ray_init._temp_dir=$ray_temp_dir
	    ++ray_kwargs.ray_init.num_gpus=$NUM_GPUS_PER_NODE
	    algorithm.adv_estimator=$ADV_ESTIMATOR
    algorithm.norm_adv_by_std_in_grpo=$NORM_ADV_BY_STD_IN_GRPO
    algorithm.rollout_correction.rollout_is=$ROLLOUT_IS_MODE
    algorithm.rollout_correction.rollout_is_threshold=$ROLLOUT_IS_THRESHOLD
    data.train_files=$TRAIN_FILE
    data.val_files=$EVAL_FILE
    data.prompt_key=$prompt_key
    ++data.skip_primary_val=True
    ++data.extra_val_prompt_keys=prompt_elicit
    data.train_batch_size=$TRAIN_BATCH_SIZE
    data.val_batch_size=$VAL_BATCH_SIZE
    data.dataloader_num_workers=$DATALOADER_NUM_WORKERS
    data.max_prompt_length=$MAX_PROMPT_LENGTH
    data.max_response_length=$MAX_RESPONSE_LENGTH
    actor_rollout_ref.model.path=$MODEL_PATH
    actor_rollout_ref.model.tokenizer_path=$tokenizer_path
    actor_rollout_ref.model.lora_rank=$LORA_RANK
    actor_rollout_ref.model.lora_alpha=$LORA_ALPHA
    actor_rollout_ref.model.target_modules=$LORA_TARGET_MODULES
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=$ENABLE_GRADIENT_CHECKPOINTING
    actor_rollout_ref.model.enable_activation_offload=$ENABLE_ACTIVATION_OFFLOAD
    ++actor_rollout_ref.model.override_config.attn_implementation=$ATTN_IMPLEMENTATION
    actor_rollout_ref.actor.use_dynamic_bsz=$USE_DYNAMIC_BSZ
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU
    actor_rollout_ref.actor.optim.lr=$LEARNING_RATE
    actor_rollout_ref.actor.optim.lr_warmup_steps=$LR_WARMUP_STEPS
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=$LR_WARMUP_STEPS_RATIO
    actor_rollout_ref.actor.optim.lr_scheduler_type=$LR_SCHEDULER_TYPE
    actor_rollout_ref.actor.use_kl_loss=$SDPO_ACTOR_USE_KL_LOSS
    actor_rollout_ref.actor.policy_loss.loss_mode=$SDPO_POLICY_LOSS_MODE
    actor_rollout_ref.actor.self_distillation.full_logit_distillation=$FULL_LOGIT_DISTILLATION
    actor_rollout_ref.actor.self_distillation.include_environment_feedback=$INCLUDE_ENVIRONMENT_FEEDBACK
    actor_rollout_ref.actor.self_distillation.environment_feedback_only_without_solution=$ENVIRONMENT_FEEDBACK_ONLY_WITHOUT_SOLUTION
    actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=$DONT_REPROMPT_ON_SELF_SUCCESS
    actor_rollout_ref.actor.self_distillation.use_span_target_mask=$SELF_DISTILLATION_USE_SPAN_TARGET_MASK
    actor_rollout_ref.actor.self_distillation.stage2_reject_clipped_responses=$STAGE2_REJECT_CLIPPED_RESPONSES
    actor_rollout_ref.actor.self_distillation.stage2_max_non_answer_prefix_chars=$STAGE2_MAX_NON_ANSWER_PREFIX_CHARS
    actor_rollout_ref.actor.self_distillation.stage2_max_non_answer_suffix_chars=$STAGE2_MAX_NON_ANSWER_SUFFIX_CHARS
    actor_rollout_ref.actor.self_distillation.remove_thinking_from_demonstration=$REMOVE_THINKING_FROM_DEMONSTRATION
    actor_rollout_ref.actor.self_distillation.success_reward_threshold=$SELF_DISTILLATION_SUCCESS_REWARD_THRESHOLD
    actor_rollout_ref.actor.self_distillation.reprompt_truncation=$SELF_DISTILLATION_REPROMPT_TRUNCATION
    "actor_rollout_ref.actor.self_distillation.reprompt_template='$REPROMPT_TEMPLATE'"
    "actor_rollout_ref.actor.self_distillation.solution_template='$SOLUTION_TEMPLATE'"
    "actor_rollout_ref.actor.self_distillation.feedback_template='$FEEDBACK_TEMPLATE'"
    actor_rollout_ref.actor.self_distillation.distillation_topk=$SELF_DISTILLATION_TOPK
    actor_rollout_ref.actor.self_distillation.distillation_add_tail=$SELF_DISTILLATION_ADD_TAIL
    actor_rollout_ref.actor.self_distillation.alpha=$SELF_DISTILLATION_ALPHA
    actor_rollout_ref.actor.self_distillation.is_clip=$SELF_DISTILLATION_IS_CLIP
    actor_rollout_ref.actor.self_distillation.max_reprompt_len=$SELF_DISTILLATION_MAX_REPROMPT_LEN
    actor_rollout_ref.actor.self_distillation.teacher_regularization=$SELF_DISTILLATION_TEACHER_REG
    actor_rollout_ref.actor.self_distillation.teacher_update_rate=$SELF_DISTILLATION_TEACHER_UPDATE_RATE
    actor_rollout_ref.actor.fsdp_config.model_dtype=$FSDP_MODEL_DTYPE
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=False
    actor_rollout_ref.actor.fsdp_config.param_offload=$ACTOR_FSDP_PARAM_OFFLOAD
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$ACTOR_FSDP_OPTIMIZER_OFFLOAD
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.dtype=bfloat16
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP_SIZE
    actor_rollout_ref.rollout.prompt_length=$ROLLOUT_PROMPT_LENGTH
    actor_rollout_ref.rollout.response_length=$ROLLOUT_RESPONSE_LENGTH
    actor_rollout_ref.rollout.max_model_len=$ROLLOUT_MAX_MODEL_LEN
    actor_rollout_ref.rollout.max_num_batched_tokens=$ROLLOUT_MAX_NUM_BATCHED_TOKENS
    actor_rollout_ref.rollout.max_num_seqs=$ROLLOUT_MAX_NUM_SEQS
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION
    actor_rollout_ref.rollout.agent.num_workers=$AGENT_LOOP_NUM_WORKERS
    actor_rollout_ref.rollout.n=$ROLLOUT_N
    actor_rollout_ref.rollout.temperature=$ROLLOUT_TEMPERATURE
    actor_rollout_ref.rollout.calculate_log_probs=$ROLLOUT_CALCULATE_LOG_PROBS
    actor_rollout_ref.rollout.disable_log_stats=$ROLLOUT_DISABLE_LOG_STATS
    actor_rollout_ref.rollout.enable_chunked_prefill=$ROLLOUT_ENABLE_CHUNKED_PREFILL
    actor_rollout_ref.rollout.log_prob_micro_batch_size=$LOG_PROB_MICRO_BATCH_SIZE
    actor_rollout_ref.ref.log_prob_micro_batch_size=$LOG_PROB_MICRO_BATCH_SIZE
    actor_rollout_ref.ref.fsdp_config.param_offload=$REF_FSDP_PARAM_OFFLOAD
    actor_rollout_ref.ref.fsdp_config.model_dtype=$FSDP_MODEL_DTYPE
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=False
    ++actor_rollout_ref.ref.override_config.attn_implementation=$ATTN_IMPLEMENTATION
    trainer.project_name=$PROJECT_NAME
    trainer.experiment_name=$experiment_name
    "trainer.logger=${TRAINER_LOGGER}"
    trainer.n_gpus_per_node=$NUM_GPUS_PER_NODE
    trainer.nnodes=$NNODES
    trainer.default_local_dir=$output_dir
    trainer.default_hdfs_dir=null
    trainer.rollout_data_dir=$rollout_data_dir
    ++trainer.seed=$SEED
    trainer.val_before_train=False
    trainer.save_freq=$SAVE_FREQ
    trainer.test_freq=$TEST_FREQ
    trainer.total_epochs=$TOTAL_EPOCHS
    trainer.critic_warmup=0
    reward_manager.source=$SDPO_REWARD_MANAGER_SOURCE
    reward_manager.name=$SDPO_REWARD_MANAGER_NAME
    reward_manager.module.path=$SDPO_REWARD_MANAGER_MODULE_PATH
    reward_model.use_reward_loop=$SDPO_REWARD_MODEL_USE_REWARD_LOOP
    ++reward_model.reward_kwargs.num_processes=$REWARD_MANAGER_NUM_PROCESSES
    custom_reward_function.name=$reward_function_name
    custom_reward_function.path=$reward_function_path
  )

  if [ -n "${ENABLE_THINKING:-}" ]; then
    common_args+=(
      ++data.apply_chat_template_kwargs.enable_thinking=$ENABLE_THINKING
    )
  fi

  if [ "${LORA_RANK:-0}" -gt 0 ] 2>/dev/null || [ -n "${LORA_ADAPTER_PATH:-}" ]; then
    common_args+=(
      actor_rollout_ref.rollout.layered_summon=True
      actor_rollout_ref.rollout.load_format=safetensors
    )
  fi

  if [ -n "${RESUME_CKPT:-}" ]; then
    common_args+=(
      trainer.resume_mode=resume_path
      trainer.resume_from_path=${RESUME_CKPT}
    )
  fi

  if [ -n "${LORA_ADAPTER_PATH:-}" ]; then
    common_args+=(
      actor_rollout_ref.model.lora_adapter_path=$LORA_ADAPTER_PATH
    )
  fi

  (
    cd "$PROJECT_ROOT"
    run_or_print_command "$main_log" "${common_args[@]}" "$@"
  )
}

ensure_training_runtime
ensure_seed_dataset

REQUESTED_MODELS=($(get_requested_model_selectors))
if [ "${#REQUESTED_MODELS[@]}" -ne 1 ]; then
  echo "standard/deduction.sh expects exactly one model." >&2
  echo "Set MODEL_SELECTOR=<model>; for qwen orchestration use sh/training/sdpo/qwen/*.sh" >&2
  exit 1
fi

run_single_model "${REQUESTED_MODELS[0]}" "$@"
