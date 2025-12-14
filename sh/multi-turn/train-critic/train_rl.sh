#!/bin/bash
# Train SQL Critic with RL using veRL (GRPO)
#
# GRPO (Group Relative Policy Optimization):
# - Sample multiple responses per prompt
# - Compute rewards based on target correctness
# - Update policy to prefer better responses
#
# Reward function:
# - Target correct: +1.0
# - Target partially correct (same clause type): +0.5
# - Score within range [1-9] (not 0 or 10): +0.2
# - Valid JSON output: +0.1
#
# Usage:
#   bash sh/multi-turn/train-critic/train_rl.sh qwen3-4b
#   bash sh/multi-turn/train-critic/train_rl.sh qwen3-30b
set -e

MODEL_TAG="${1:-qwen3-4b}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

# Model paths
case "$MODEL_TAG" in
    qwen3-4b)
        MODEL_PATH="models/qwen3-4b"
        # Use SFT checkpoint if available
        SFT_MODEL="models/critic/${MODEL_TAG}"
        TP_SIZE=1
        BATCH_SIZE=4
        ;;
    qwen3-30b)
        MODEL_PATH="models/qwen3-30b"
        SFT_MODEL="models/critic/${MODEL_TAG}"
        TP_SIZE=2
        BATCH_SIZE=2
        ;;
    *)
        echo "Unknown model: $MODEL_TAG"
        echo "Usage: $0 [qwen3-4b|qwen3-30b]"
        exit 1
        ;;
esac

# Check if SFT model exists, otherwise use base model
if [ -d "$SFT_MODEL" ]; then
    INIT_MODEL="$SFT_MODEL"
    echo "Using SFT checkpoint: $SFT_MODEL"
else
    INIT_MODEL="$MODEL_PATH"
    echo "Warning: SFT model not found, using base model: $MODEL_PATH"
fi

# Paths
DATA_INPUT="data/critic-data/full/v3/synsql/origin/${MODEL_TAG}/critic_training.jsonl"
DATA_OUTPUT="data/critic-train/${MODEL_TAG}"
OUTPUT_MODEL="models/critic-rl/${MODEL_TAG}"

echo "========================================================================"
echo "SQL Critic RL Training (GRPO)"
echo "========================================================================"
echo "Model: ${MODEL_TAG}"
echo "Init model: ${INIT_MODEL}"
echo "Input data: ${DATA_INPUT}"
echo "Output: ${OUTPUT_MODEL}"
echo "========================================================================"

cd "$PROJECT_ROOT"

# Step 1: Prepare RL training data (if not already done)
if [ ! -f "${DATA_OUTPUT}/rl/train.jsonl" ]; then
    echo ""
    echo "=== Step 1: Preparing RL training data ==="
    python src/sql-repair/detector/prepare_training_data.py \
        --input "$DATA_INPUT" \
        --output "$DATA_OUTPUT" \
        --format rl
else
    echo ""
    echo "=== Step 1: RL data already exists, skipping ==="
fi

# Step 2: Create veRL config
echo ""
echo "=== Step 2: Creating veRL config ==="
mkdir -p configs/verl

cat > "configs/verl/critic_grpo_${MODEL_TAG}.yaml" << EOF
# veRL GRPO config for SQL Critic training

# Model
model:
  path: ${INIT_MODEL}
  trust_remote_code: true

# Data
data:
  train_file: ${PROJECT_ROOT}/${DATA_OUTPUT}/rl/train.jsonl
  val_file: ${PROJECT_ROOT}/${DATA_OUTPUT}/rl/val.jsonl
  prompt_key: prompt
  max_prompt_length: 1536
  max_response_length: 512

# Training
training:
  algorithm: grpo
  num_episodes: 1000
  batch_size: ${BATCH_SIZE}
  mini_batch_size: 2
  gradient_accumulation_steps: 4

  # GRPO specific
  num_samples_per_prompt: 4
  kl_coef: 0.1
  clip_range: 0.2

  # Optimizer
  learning_rate: 1.0e-6
  weight_decay: 0.01
  warmup_ratio: 0.1

  # Mixed precision
  bf16: true

# Reward
reward:
  # Custom reward function for SQL critic
  type: custom
  reward_script: ${PROJECT_ROOT}/src/sql-repair/detector/reward_function.py

# Output
output:
  dir: ${OUTPUT_MODEL}
  save_steps: 100
  logging_steps: 10

# Distributed
distributed:
  tp_size: ${TP_SIZE}
EOF

echo "Created: configs/verl/critic_grpo_${MODEL_TAG}.yaml"

# Step 3: Create reward function
echo ""
echo "=== Step 3: Creating reward function ==="

cat > "src/sql-repair/detector/reward_function.py" << 'REWARD_EOF'
"""
Reward function for SQL Critic RL training.

Rewards:
- Target correct: +1.0 (main reward)
- Score reasonable (not 0 or 10): +0.2
- Valid JSON output: +0.1
"""

import json
import re
from typing import Dict, Any, List

CLAUSE_TYPES = ["SELECT", "FROM", "WHERE", "JOIN", "GROUP_BY", "HAVING", "ORDER_BY", "LIMIT", "NONE", "GENERAL"]


def parse_response(response: str) -> Dict:
    """Parse JSON response from model."""
    try:
        # Try to find JSON in response
        json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        return {}
    except json.JSONDecodeError:
        return {}


def compute_reward(
    response: str,
    gold_target: str,
    gold_score: int,
    **kwargs
) -> float:
    """Compute reward for a single response."""
    reward = 0.0

    # Parse response
    parsed = parse_response(response)

    # Reward for valid JSON
    if parsed:
        reward += 0.1
    else:
        return reward  # Invalid output, minimal reward

    # Reward for correct target (main reward)
    pred_target = parsed.get('target', '').upper()
    if pred_target == gold_target:
        reward += 1.0
    elif pred_target in CLAUSE_TYPES:
        # Partial credit for valid but wrong target
        reward += 0.1

    # Reward for reasonable score
    scores = parsed.get('scores', {})
    if scores:
        confidence = scores.get('confidence', 5)
        # Penalize extreme scores (0 or 10) for wrong predictions
        if 1 <= confidence <= 9:
            reward += 0.2
        # Extra penalty for giving 10 to wrong SQL
        if confidence == 10 and not kwargs.get('matches_gold', False):
            reward -= 0.3

    # Reward for having reasoning
    if parsed.get('reasoning'):
        reward += 0.1

    return reward


def batch_compute_rewards(
    responses: List[str],
    batch_data: List[Dict],
) -> List[float]:
    """Compute rewards for a batch of responses."""
    rewards = []
    for response, data in zip(responses, batch_data):
        r = compute_reward(
            response=response,
            gold_target=data.get('gold_target', 'GENERAL'),
            gold_score=data.get('gold_score', 5),
            matches_gold=data.get('matches_gold', False),
        )
        rewards.append(r)
    return rewards
REWARD_EOF

echo "Created: src/sql-repair/detector/reward_function.py"

# Step 4: Run RL training
echo ""
echo "=== Step 4: Running GRPO training ==="

# Check if verl is installed
if ! python -c "import verl" 2>/dev/null; then
    echo "Warning: veRL not installed. Install with:"
    echo "  pip install verl"
    echo ""
    echo "Or run manually with the config file:"
    echo "  python -m verl.trainer.main --config configs/verl/critic_grpo_${MODEL_TAG}.yaml"
    echo ""
    echo "Alternative: Use TRL's PPO/DPO trainer"
    exit 0
fi

# Run training
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m verl.trainer.main \
    --config "configs/verl/critic_grpo_${MODEL_TAG}.yaml"

echo ""
echo "========================================================================"
echo "RL Training completed!"
echo "Model saved to: ${OUTPUT_MODEL}"
echo "========================================================================"
