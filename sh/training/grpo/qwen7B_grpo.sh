#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f sh/aux/launcher_common.sh ] && [ "$PWD" != "/" ]; do cd ..; done; pwd)/sh/aux/launcher_common.sh"
ensure_8gpu_launcher "${BASH_SOURCE[0]}" "$@"

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi
export WANDB_MODE="${WANDB_MODE:-offline}"

# CUDA environment setup for flashinfer JIT compilation
# export CUDA_HOME=/usr/local/cuda-12.8
# export PATH=$CUDA_HOME/bin:$PATH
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

# Python path setup for reward function imports
export PYTHONPATH="$PWD/src:$PYTHONPATH"

DATA_DIR_PATH=data/SynSQL-2.5M

ALGO=GRPO
RUN_ID=Gen-Start0
GPU_ENV=8GPU
MODEL_ENV=qwen2.5-coder-7b
PROJECT_NAME=TTS2

CHECKPOINT_PATH=checkpoints
MODEL_PATH=models/$MODEL_ENV
EXPERIMENT_NAME=$GPU_ENV-$MODEL_ENV-$ALGO-$RUN_ID

# ====== (可选) 断点续训：把这个路径改成你要继续训练的 ckpt 目录；留空则从头训练 ======
# 举例：logs/SQL-R1/8GPU-Qwen2.5-Coder-3B-Instruct-3B/checkpoints/step_010000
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

# Reward detail logging is opt-in; VERL file logger carries training metrics.
if [ -n "${REWARD_LOG_DIR:-}" ]; then
    rm -rf "$REWARD_LOG_DIR"
    mkdir -p "$REWARD_LOG_DIR"
    export REWARD_LOG_DIR
    echo "Reward 详细日志将保存到: $REWARD_LOG_DIR"
else
    unset REWARD_LOG_DIR
    echo "Reward 详细日志默认关闭；如需启用请显式设置 REWARD_LOG_DIR"
fi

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

  algorithm.adv_estimator=grpo
  data.train_files=$DATA_DIR_PATH/train.parquet
  data.val_files=$DATA_DIR_PATH/test.parquet

  # ---- Batch 设置（推荐）----
  # 全局一次迭代消耗的样本数
  data.train_batch_size=128
  data.val_batch_size=128
  data.dataloader_num_workers=32

  # token 上限
  data.max_prompt_length=4096
  data.max_response_length=8192

  actor_rollout_ref.model.path=$MODEL_PATH
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True

  # ---- 优化切分：mini & micro ----
  # 全局 mini-batch（train_batch_size 会被切成 train/mini 次 optimizer step）
  actor_rollout_ref.actor.ppo_mini_batch_size=32
  # 每卡 micro-batch（显存相关；新版本必须使用 ppo_micro_batch_size_per_gpu）
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16

  # 学习率 & KL（GRPO 常规）
  # ✅ 修复：batch size 增加 8 倍，lr 也相应增加
  actor_rollout_ref.actor.optim.lr=2e-6  # 原来 3e-7，现在约 6-7 倍
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.001  # KL loss 系数（添加到训练 loss）
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  algorithm.kl_ctrl.kl_coef=0.001  # KL penalty 系数（添加到 reward）
  trainer.critic_warmup=0

  # FSDP 优化配置
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=False
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False


  # ---- vLLM rollout 设置 ----
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.dtype=bfloat16
  # 3B 通常无需张量并行；如需 TP 可改为 2/4
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6
  actor_rollout_ref.rollout.n=8
  actor_rollout_ref.rollout.temperature=1.1
  actor_rollout_ref.rollout.disable_log_stats=False
  actor_rollout_ref.rollout.enable_chunked_prefill=True

  # log_prob 评估 micro-batch（可视显存调大/小）
  actor_rollout_ref.rollout.log_prob_micro_batch_size=48
  actor_rollout_ref.ref.log_prob_micro_batch_size=48
  actor_rollout_ref.ref.fsdp_config.param_offload=False
  actor_rollout_ref.ref.fsdp_config.reshard_after_forward=False
  actor_rollout_ref.ref.fsdp_config.forward_prefetch=True

  # ---- 训练器与日志 ----
  trainer.logger=['wandb','file']
  trainer.project_name=$PROJECT_NAME
  trainer.experiment_name=$EXPERIMENT_NAME
  trainer.n_gpus_per_node=8
  trainer.nnodes=1
  trainer.default_local_dir=$CHECKPOINT_PATH/$EXPERIMENT_NAME
  trainer.default_hdfs_dir=null

  # 频率：适当放宽，减少 I/O 压力
  trainer.val_before_train=False
  trainer.save_freq=15
  trainer.test_freq=100
  trainer.total_epochs=30

  # ---- 自定义 Reward 函数 ----
  custom_reward_function.name=compute_score
  # custom_reward_function.path=src/rewards/single_turn.py
  custom_reward_function.path=pkg://trainer.rewards.single_turn

  # ---- Reward Manager 并行配置 ----
  # 使用 prime 模式启用多进程并行计算 reward（默认 naive 是顺序执行）
  # reward_model.reward_manager=prime
  reward_model.use_reward_loop=False
  reward_manager.name=prime
  reward_manager.source=register
  # 如需调整并行进程数，可在 compute_score 函数中修改 num_processes 参数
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
export TORCH_COMPILE_DISABLE=1
python -m verl.trainer.main_ppo "${COMMON_ARGS[@]}" $@ >> logs/training/$MODEL_ENV/${ALGO}_${TIMESTAMP}.log 2>&1 &
