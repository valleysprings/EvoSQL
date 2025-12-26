#!/bin/bash
# RL training (GRPO) for SQL Critic - Qwen2.5-Coder-7B (8 GPUs)
set -ex

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../../.."

MODEL_TAG="qwen2.5-7b"
MODEL_PATH="models/critic/qwen2.5-7b"  # SFT trained model path
DATA_INPUT="data/critic-data/full/v3/synsql/origin/${MODEL_TAG}/critic_training.jsonl"
DATA_OUTPUT="data/critic-train/${MODEL_TAG}/verl"
LOG_DIR="logs/critic-training/rl"
LOG_FILE="${LOG_DIR}/${MODEL_TAG}.log"
OUTPUT_DIR="models/critic-rl/${MODEL_TAG}"

cd "$PROJECT_ROOT"
mkdir -p "$LOG_DIR" "$DATA_OUTPUT" "$OUTPUT_DIR"

echo "========================================================================"
echo "SQL Critic RL (GRPO) - ${MODEL_TAG}"
echo "Log: ${LOG_FILE}"
echo "========================================================================"

if [ ! -f "$DATA_INPUT" ]; then
    echo "Error: Training data not found: $DATA_INPUT"
    exit 1
fi

# Step 1: Convert data to parquet format if needed
if [ ! -f "${DATA_OUTPUT}/train.parquet" ]; then
    echo "Converting data to parquet format..."
    python -c "
import json
import pandas as pd
import os

input_path = '${DATA_INPUT}'
output_dir = '${DATA_OUTPUT}'

data = []
with open(input_path, 'r') as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))

print(f'Loaded {len(data)} examples')

def build_prompt(item):
    return f'''You are a SQL critic. Analyze the following SQL query.

Database: {item.get('db_id', 'unknown')}
Question: {item.get('question', '')}

SQL Query:
{item.get('pred_sql', '')}

Execution Result: {item.get('exec_result', '')}

Gold SQL:
{item.get('gold_sql', '')}

Gold Result: {item.get('gold_result', '')}

Provide assessment in JSON format:
{{\"target\": \"<clause>\", \"scores\": {{...}}, \"reasoning\": \"...\"}}'''

records = []
for item in data:
    records.append({
        'prompt': build_prompt(item),
        'data_source': 'sql_critic',
        'reward_model': {
            'ground_truth': item.get('correct_target', 'GENERAL'),
            'gold_score': item.get('correct_score', 5),
            'matches_gold': item.get('matches_gold', False),
        }
    })

split_idx = int(len(records) * 0.9)
pd.DataFrame(records[:split_idx]).to_parquet(f'{output_dir}/train.parquet', index=False)
pd.DataFrame(records[split_idx:]).to_parquet(f'{output_dir}/val.parquet', index=False)
print(f'Saved to {output_dir}')
"
fi

# Step 2: Run GRPO training with veRL
# Configuration: 8 GPUs, data parallel (no TP), mixed precision (bf16)
{
    echo "========================================================================"
    echo "SQL Critic RL (GRPO) - ${MODEL_TAG}"
    echo "Start: $(date)"
    echo "========================================================================"

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        data.train_files="${PROJECT_ROOT}/${DATA_OUTPUT}/train.parquet" \
        data.val_files="${PROJECT_ROOT}/${DATA_OUTPUT}/val.parquet" \
        data.train_batch_size=64 \
        data.max_prompt_length=1536 \
        data.max_response_length=512 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.reward_fn_key=reward_model \
        actor_rollout_ref.model.path="${PROJECT_ROOT}/${MODEL_PATH}" \
        actor_rollout_ref.model.trust_remote_code=True \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=16 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.1 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
        actor_rollout_ref.rollout.n=4 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.use_kl_in_reward=False \
        custom_reward_function.path="${PROJECT_ROOT}/src/multi_turn/rewards/multi_turn_critic.py" \
        custom_reward_function.name=compute_score \
        trainer.critic_warmup=0 \
        trainer.logger='["console"]' \
        trainer.project_name='sql_critic_grpo' \
        trainer.experiment_name="${MODEL_TAG}" \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=1 \
        trainer.save_freq=50 \
        trainer.test_freq=10 \
        trainer.total_epochs=10 \
        trainer.default_local_dir="${PROJECT_ROOT}/${OUTPUT_DIR}"

    echo "========================================================================"
    echo "Done!"
    echo "End: $(date)"
    echo "========================================================================"
} 2>&1 | tee "$LOG_FILE"
