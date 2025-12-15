"""
Reward function for SQL Critic RL training.

Rewards:
- Valid JSON with all required fields: 0 (baseline)
- Invalid JSON or missing fields: -1
- Score within 2 of gold: +0.5
- Target correct: +1.0
"""

import json
import re
from typing import Dict, Any, List, Optional

CLAUSE_TYPES = ["SELECT", "FROM", "WHERE", "JOIN", "GROUP_BY", "HAVING", "ORDER_BY", "LIMIT", "NONE", "GENERAL"]
REQUIRED_FIELDS = ["target", "scores", "reasoning"]
REQUIRED_SCORES = ["syntax", "schema", "logic", "completeness", "confidence"]


def parse_response(response: str) -> Optional[Dict]:
    """Parse JSON response from model. Returns None if invalid."""
    try:
        # Try to find JSON in response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        return None
    except json.JSONDecodeError:
        return None


def validate_output(parsed: Dict) -> bool:
    """Check if output has all required fields."""
    if not parsed:
        return False

    # Check required top-level fields
    for field in REQUIRED_FIELDS:
        if field not in parsed:
            return False

    # Check target is valid
    if parsed.get('target', '').upper() not in CLAUSE_TYPES:
        return False

    # Check scores has required sub-fields
    scores = parsed.get('scores', {})
    if not isinstance(scores, dict):
        return False
    for score_field in REQUIRED_SCORES:
        if score_field not in scores:
            return False
        # Check score is a number
        if not isinstance(scores[score_field], (int, float)):
            return False

    return True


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

    # Check valid JSON with all required fields
    if not validate_output(parsed):
        return -1.0  # Invalid output penalty

    # Baseline: valid JSON = 0 points (no bonus, no penalty)

    # Reward for score within 2 of gold
    confidence = parsed['scores'].get('confidence', 5)
    if abs(confidence - gold_score) <= 2:
        reward += 0.5

    # Reward for correct target
    pred_target = parsed.get('target', '').upper()
    if pred_target == gold_target.upper():
        reward += 1.0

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


# veRL compatible interface
def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Dict = None,
    **kwargs
) -> float:
    """veRL-compatible wrapper for compute_reward."""
    extra_info = extra_info or {}
    return compute_reward(
        response=solution_str,
        gold_target=ground_truth,
        gold_score=extra_info.get('gold_score', 5),
        matches_gold=extra_info.get('matches_gold', False),
    )
