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
