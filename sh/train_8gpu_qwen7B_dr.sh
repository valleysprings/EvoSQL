# export WANDB_API_KEY=a2f19d964ec329346619a286b81eeca20e6b0089
# export WANDB_MODE=offline
# export VLLM_ATTENTION_BACKEND=XFORMERS

# DATA_DIR_PATH=data

# RUN_ID=omni7B
# GPU_ENV=8GPU
# MODEL_ENV=OmniSQL7B
# PROJECT_NAME=SQL-R1
        
# LOG_PATH=logs/$PROJECT_NAME
# MODEL_PATH=models/$MODEL_ENV
# EXPERIMENT_NAME=$GPU_ENV-$MODEL_ENV-$RUN_ID

# mkdir -p $LOG_PATH

# set -x

# # nvidia-smi
# # conda activate sqlr1

# python -m verl.trainer.main_ppo \
#     algorithm.adv_estimator=grpo \
#     data.train_files=$DATA_DIR_PATH/train.parquet \
#     data.val_files=$DATA_DIR_PATH/test.parquet \
#     data.train_batch_size=8 \
#     data.val_batch_size=8 \
#     data.max_prompt_length=4096 \
#     data.max_response_length=2048 \
#     actor_rollout_ref.model.path=$MODEL_PATH \
#     actor_rollout_ref.actor.optim.lr=3e-7 \
#     actor_rollout_ref.model.use_remove_padding=True \
#     actor_rollout_ref.actor.ppo_mini_batch_size=8 \
#     actor_rollout_ref.actor.ppo_micro_batch_size=8 \
#     actor_rollout_ref.actor.use_kl_loss=True \
#     actor_rollout_ref.actor.kl_loss_coef=0.001 \
#     actor_rollout_ref.actor.kl_loss_type=low_var_kl \
#     actor_rollout_ref.model.enable_gradient_checkpointing=True \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True \
#     actor_rollout_ref.actor.fsdp_config.grad_offload=True \
#     actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     actor_rollout_ref.rollout.log_prob_micro_batch_size=80 \
#     actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
#     actor_rollout_ref.rollout.name=vllm \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.2 \
#     actor_rollout_ref.rollout.n=8 \
#     actor_rollout_ref.rollout.temperature=1.1 \
#     actor_rollout_ref.ref.log_prob_micro_batch_size=80 \
#     actor_rollout_ref.ref.fsdp_config.param_offload=True \
#     algorithm.kl_ctrl.kl_coef=0.001 \
#     trainer.critic_warmup=0 \
#     trainer.logger=['wandb'] \
#     trainer.project_name=$PROJECT_NAME \
#     trainer.experiment_name=$EXPERIMENT_NAME \
#     trainer.n_gpus_per_node=8 \
#     trainer.nnodes=1 \
#     trainer.default_local_dir=$LOG_PATH/$EXPERIMENT_NAME \
#     trainer.default_hdfs_dir=null \
#     trainer.save_freq=100 \
#     trainer.test_freq=100 \
#     trainer.total_epochs=10 $@ 2>&1 | tee $LOG_PATH/$MODEL_ENV/grpo.log

export WANDB_API_KEY=a2f19d964ec329346619a286b81eeca20e6b0089
export WANDB_MODE=offline
export VLLM_ATTENTION_BACKEND=XFORMERS

DATA_DIR_PATH=data

RUN_ID=7B
GPU_ENV=8GPU
MODEL_ENV=Qwen2.5-Coder-7B-Instruct
PROJECT_NAME=SQL-R1
        
LOG_PATH=logs/$PROJECT_NAME
MODEL_PATH=models/$MODEL_ENV
EXPERIMENT_NAME=$GPU_ENV-$MODEL_ENV-$RUN_ID

# ====== (可选) 断点续训：把这个路径改成你要继续训练的 ckpt 目录；留空则从头训练 ======
# 举例：logs/SQL-R1/8GPU-Qwen2.5-Coder-3B-Instruct-3B/checkpoints/step_010000
RESUME_CKPT=""   # 留空表示不续训；若要续训，把引号里改成 ckpt 路径

mkdir -p $LOG_PATH/$MODEL_ENV
set -x

# nvidia-smi
# conda activate sqlr1

# ====== 公共参数（续训与新训共用） ======
COMMON_ARGS=(
  algorithm.adv_estimator=grpo
  algorithm.norm_adv_by_std_in_grpo=False
  data.train_files=$DATA_DIR_PATH/train.parquet
  data.val_files=$DATA_DIR_PATH/test.parquet

  # ---- Batch 设置（推荐）----
  # 全局一次迭代消耗的样本数
  data.train_batch_size=128
  data.val_batch_size=16

  # token 上限
  data.max_prompt_length=4096
  data.max_response_length=2048

  actor_rollout_ref.model.path=$MODEL_PATH
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.loss_agg_mode="seq-mean-token-sum-norm"

  # ---- 优化切分：mini & micro ----
  # 全局 mini-batch（train_batch_size 会被切成 train/mini 次 optimizer step）
  actor_rollout_ref.actor.ppo_mini_batch_size=64
  # 每卡 micro-batch（显存相关；替代旧的 ppo_micro_batch_size）
  actor_rollout_ref.actor.ppo_micro_batch_size=8

  # 学习率 & KL（GRPO 常规）
  actor_rollout_ref.actor.optim.lr=3e-7
  actor_rollout_ref.actor.use_kl_loss=False
  actor_rollout_ref.actor.kl_loss_coef=0.001
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  algorithm.kl_ctrl.kl_coef=0.001
  trainer.critic_warmup=0

  # FSDP/offload（你原本的设定保留）
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.grad_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False

  # ---- vLLM rollout 设置 ----
  actor_rollout_ref.rollout.name=vllm
  # 3B 通常无需张量并行；如需 TP 可改为 2/4
  actor_rollout_ref.rollout.tensor_model_parallel_size=4
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4
  actor_rollout_ref.rollout.n=8
  actor_rollout_ref.rollout.temperature=1.1

  # log_prob 评估 micro-batch（可视显存调大/小）
  actor_rollout_ref.rollout.log_prob_micro_batch_size=12
  actor_rollout_ref.ref.log_prob_micro_batch_size=12
  actor_rollout_ref.ref.fsdp_config.param_offload=True

  # ---- 训练器与日志 ----
  trainer.logger=['wandb']
  trainer.project_name=$PROJECT_NAME
  trainer.experiment_name=$EXPERIMENT_NAME
  trainer.n_gpus_per_node=8
  trainer.nnodes=1
  trainer.default_local_dir=$LOG_PATH/$EXPERIMENT_NAME
  trainer.default_hdfs_dir=null

  # 频率：适当放宽，减少 I/O 压力
  trainer.save_freq=25
  trainer.test_freq=25
  trainer.total_epochs=5
)

# ====== 根据是否续训，追加相应参数 ======
if [ -n "$RESUME_CKPT" ]; then
  # 一些 VERL 版本使用如下键名（示例）。若你安装的版本键名不同，
  # 把这两行改成你版本对应的 resume 配置键即可。
  COMMON_ARGS+=(
    trainer.resume_training=True
    trainer.resume_from_checkpoint=$RESUME_CKPT
  )
fi

nohup python -m verl.trainer.main_ppo \
  "${COMMON_ARGS[@]}" $@ 2>&1 >> $LOG_PATH/$MODEL_ENV/drgrpo.log &
