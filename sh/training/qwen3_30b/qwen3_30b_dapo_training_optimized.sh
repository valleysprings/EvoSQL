export WANDB_API_KEY=a2f19d964ec329346619a286b81eeca20e6b0089
export WANDB_MODE=offline

# CUDA environment setup for flashinfer JIT compilation
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Fix vLLM CUDA symmetric memory allocation conflict
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_CUDA_SYMMETRIC_MEMORY=0  # 禁用 CUDA symmetric memory
export VLLM_CONFIGURE_LOGGING=0  # 避免日志配置冲突
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=0
# 关键：禁用 PyTorch 的 symmetric memory
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
# export NCCL_P2P_DISABLE=1  # ❌ 注释掉：这会强制走 IB 网络，而你的 IB 有问题
export NCCL_P2P_LEVEL=NVL  # ✅ 优先使用 NVLink/PCIe P2P
export NCCL_IB_DISABLE=1   # ✅ 禁用 InfiniBand（因为你的 IB 有故障）
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

DATA_DIR_PATH=data

ALGO=DAPO
RUN_ID=BASE 
GPU_ENV=8GPU
MODEL_ENV=qwen3-30b
PROJECT_NAME=SQL-R1

CHECKPOINT_PATH=checkpoints
MODEL_PATH=models/$MODEL_ENV
EXPERIMENT_NAME=$GPU_ENV-$MODEL_ENV-$ALGO-$RUN_ID

# ====== (可选) 断点续训：把这个路径改成你要继续训练的 ckpt 目录；留空则从头训练 ======
# 举例：logs/SQL-R1/8GPU-qwen3-30b/checkpoints/step_010000
RESUME_CKPT=""   # 留空表示不续训；若要续训，把引号里改成 ckpt 路径

mkdir -p $CHECKPOINT_PATH/$EXPERIMENT_NAME

# 生成时间戳用于日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 设置 wandb 保存路径（按实验名称组织）
export WANDB_DIR=wandb/$EXPERIMENT_NAME
mkdir -p $WANDB_DIR

# 设置 file logger 输出路径（保存训练指标）
METRICS_LOG_DIR=logs/metrics
mkdir -p $METRICS_LOG_DIR/${EXPERIMENT_NAME}
export VERL_FILE_LOGGER_PATH=$METRICS_LOG_DIR/${EXPERIMENT_NAME}/${TIMESTAMP}.jsonl
echo "训练指标将保存到: $VERL_FILE_LOGGER_PATH"

# 设置 reward 详细日志输出路径（保存每个样本的 reward 计算详情）
# 按照 model/algorithm 分层组织
REWARD_LOG_DIR=logs/reward_details/${MODEL_ENV}/${ALGO}/${EXPERIMENT_NAME}
# 如果存在删掉，不存在不用管
rm -rf $REWARD_LOG_DIR
mkdir -p $REWARD_LOG_DIR
export REWARD_LOG_DIR=$REWARD_LOG_DIR
echo "Reward 详细日志将保存到: $REWARD_LOG_DIR"

MAIN_LOG_DIR=logs/training/${MODEL_ENV}
mkdir -p $MAIN_LOG_DIR

set -x

# nvidia-smi
# conda activate sqlr1

# ====== 公共参数（续训与新训共用） ======
COMMON_ARGS=(
  # 禁用 Hydra 的 outputs 目录
  hydra.run.dir=.
  hydra.output_subdir=null

  # ---- 数据配置 ----
  data.train_files=$DATA_DIR_PATH/train.parquet
  data.val_files=$DATA_DIR_PATH/test.parquet
  data.prompt_key=prompt
  data.truncation='left'

  # ---- Batch 设置 ----
  data.train_batch_size=1024
  data.val_batch_size=128
  data.gen_batch_size=1024
  data.dataloader_num_workers=32

  # ---- Token 上限 ----
  data.max_prompt_length=4096
  data.max_response_length=2048

  # ==================================================================
  # 🔥 关键优化：模型配置 - 强制使用 bf16
  # ==================================================================
  actor_rollout_ref.model.path=$MODEL_PATH
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True

  # ==================================================================
  # 🔥 关键优化：FSDP Actor 配置 - 使用 bf16 训练
  # ==================================================================
  actor_rollout_ref.actor.ppo_mini_batch_size=128
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8

  # 优化器配置
  actor_rollout_ref.actor.optim.lr=3e-6
  actor_rollout_ref.actor.optim.lr_warmup_steps=10
  actor_rollout_ref.actor.optim.weight_decay=0.1

  # 损失函数配置
  actor_rollout_ref.actor.use_kl_loss=False
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.grad_clip=1.0
  actor_rollout_ref.actor.loss_agg_mode="token-mean"

  # 🔥 FSDP Actor 训练精度配置
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16       # ✅ 新增：核心优化！
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=False # ✅ 优化：减少通信开销
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False

  # ==================================================================
  # 🔥 关键优化：Reference Model 配置 - 使用 bf16
  # ==================================================================
  actor_rollout_ref.ref.log_prob_micro_batch_size=48
  actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16
  actor_rollout_ref.ref.fsdp_config.param_offload=False
  actor_rollout_ref.ref.fsdp_config.reshard_after_forward=False  # ✅ 优化：同 actor
  actor_rollout_ref.ref.fsdp_config.forward_prefetch=True        # ✅ 优化：同 actor

  # ==================================================================
  # 🔥 vLLM Rollout 优化配置
  # ==================================================================
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.dtype=bfloat16
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.55
  actor_rollout_ref.rollout.enable_chunked_prefill=True
  actor_rollout_ref.rollout.n=8
  actor_rollout_ref.rollout.temperature=1.1
  actor_rollout_ref.rollout.log_prob_micro_batch_size=48

  # ---- 算法配置 ----
  algorithm.adv_estimator=grpo
  algorithm.use_kl_in_reward=False
  algorithm.kl_ctrl.kl_coef=0.0
  algorithm.filter_groups.enable=False
  algorithm.filter_groups.metric=seq_reward
  algorithm.filter_groups.metric_threshold=-1
  algorithm.filter_groups.max_num_gen_batches=100

  # ---- 训练器配置 ----
  trainer.logger='["wandb","file"]'
  trainer.project_name=$PROJECT_NAME
  trainer.experiment_name=$EXPERIMENT_NAME
  trainer.n_gpus_per_node=8
  trainer.nnodes=1
  trainer.default_local_dir=$CHECKPOINT_PATH/$EXPERIMENT_NAME
  trainer.default_hdfs_dir=null

  # 频率：适当放宽，减少 I/O 压力
  trainer.save_freq=15
  trainer.test_freq=100
  trainer.total_epochs=10

  # ---- 自定义 Reward 函数 ----
  custom_reward_function.name=compute_score
  custom_reward_function.path=rewards/sql.py

  # ---- Reward Manager 配置 ----
  reward_model.reward_manager=dapo
  reward_model.overlong_buffer.enable=False
  reward_model.overlong_buffer.len=512
  reward_model.overlong_buffer.penalty_factor=1.0
)

# ====== 根据是否续训，追加相应参数 ======
if [ -n "$RESUME_CKPT" ]; then
  COMMON_ARGS+=(
    trainer.resume_training=True
    trainer.resume_from_checkpoint=$RESUME_CKPT
  )
fi

nohup python -m recipe.dapo.main_dapo \
  "${COMMON_ARGS[@]}" $@ 2>&1 >> logs/training/$MODEL_ENV/${ALGO}_${TIMESTAMP}.log &
