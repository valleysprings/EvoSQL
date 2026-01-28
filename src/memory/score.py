"""
Candidate Score Management - Confidence computation with temporal decay and consistency.

Key concepts:
- score_history: List of (confidence, timestamp) tuples
- Temporal decay: score * gamma^(current_iter - timestamp)
- Consistency bonus: Reward candidates with results matching others
- Stability bonus: Reward stable scores across iterations
"""

from typing import List, Dict, Tuple
from collections import Counter


def compute_decayed_confidence(
    score_history: List[Tuple[float, int]],
    current_iter: int,
    gamma: float = 0.9,
    consistency_bonus: float = 0.0,
) -> float:
    """
    Compute confidence with temporal decay and consistency bonus.

    Formula:
    - For each (score, timestamp): decayed = score * gamma^(current_iter - timestamp)
    - base_confidence = mean(all decayed scores)
    - final_confidence = base_confidence + consistency_bonus

    Args:
        score_history: List of (confidence, timestamp) tuples
        current_iter: Current iteration for decay calculation
        gamma: Decay factor (0 < gamma <= 1)
        consistency_bonus: Bonus from result consistency

    Returns:
        Final confidence score
    """
    if not score_history:
        return 0.0

    decayed_scores = []
    for conf, timestamp in score_history:
        time_diff = current_iter - timestamp
        decayed = conf * (gamma ** time_diff)
        decayed_scores.append(decayed)

    base_confidence = sum(decayed_scores) / len(decayed_scores)
    return base_confidence + consistency_bonus


def compute_decayed_verifier_scores(
    verifier_history: List[Tuple[Dict, int]],
    current_iter: int,
    gamma: float = 0.9
) -> Dict[str, float]:
    """
    Compute decayed verifier scores for all dimensions.

    Args:
        verifier_history: List of (verifier_scores_dict, timestamp) tuples
        current_iter: Current iteration for decay calculation
        gamma: Decay factor

    Returns:
        Dict with decayed average for each dimension
    """
    if not verifier_history:
        return {'syntax': 0, 'schema': 0, 'logic': 0, 'completeness': 0, 'confidence': 0}

    keys = ['syntax', 'schema', 'logic', 'completeness']
    result = {k: 0.0 for k in keys}

    for scores, timestamp in verifier_history:
        time_diff = current_iter - timestamp
        decay = gamma ** time_diff
        for k in keys:
            result[k] += scores.get(k, 0) * decay

    n = len(verifier_history)
    for k in keys:
        result[k] /= n

    return result


def compute_consistency_bonuses(
    candidates: List[Dict],
    weight: float = 0.5,
    max_score: float = 10.0,
) -> Dict[str, float]:
    """
    Compute consistency bonus for candidates based on result agreement.

    Formula:
        consistency_ratio = count(same_result) / count(all_valid)
        bonus = weight * max_score * consistency_ratio

    Args:
        candidates: List of candidate dicts
        weight: Bonus weight (default 0.5)
        max_score: Maximum confidence score (default 10)

    Returns:
        Dict mapping result_hash -> consistency_bonus
    """
    valid_candidates = [c for c in candidates if c.get('valid', False)]
    n_valid = len(valid_candidates)

    if n_valid == 0:
        return {}

    hash_counts = Counter(
        c.get('exec_info', {}).get('result_hash')
        for c in valid_candidates
        if c.get('exec_info', {}).get('result_hash') is not None
    )

    return {
        h: weight * max_score * (count / n_valid)
        for h, count in hash_counts.items()
    }


# def compute_stability_bonus(
#     score_history: List[Tuple[float, int]],
#     stability_weight: float = 0.2,
#     max_score: float = 10.0,
# ) -> float:
#     """
#     Compute stability bonus for consistent scores across iterations.

#     If scores are stable (low variance), the candidate is more reliable.

#     Args:
#         score_history: List of (confidence, timestamp) tuples
#         stability_weight: Bonus weight (default 0.2)
#         max_score: Maximum score (default 10)

#     Returns:
#         Stability bonus (0 to weight * max_score)
#     """
#     if len(score_history) < 2:
#         return 0.0

#     scores = [s for s, _ in score_history]
#     mean_score = sum(scores) / len(scores)

#     if mean_score == 0:
#         return 0.0

#     # Coefficient of variation (lower = more stable)
#     variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
#     std_dev = variance ** 0.5
#     cv = std_dev / mean_score if mean_score > 0 else 1.0

#     # Convert to bonus: lower CV = higher bonus
#     # CV=0 -> full bonus, CV>=1 -> no bonus
#     stability_ratio = max(0, 1 - cv)
#     return stability_weight * max_score * stability_ratio


def update_candidate_scores(
    candidates: List[Dict],
    scored_candidates: List[Dict],
    current_iter: int,
    normalize_sql_fn,
    gamma: float = 0.9,
    consistency_weight: float = 0.5,
):
    """
    Update confidence scores with temporal decay and consistency bonus.

    Args:
        candidates: Pool candidates to update
        scored_candidates: List of candidates with new scores
        current_iter: Current iteration
        normalize_sql_fn: Function to normalize SQL
        gamma: Decay factor
        consistency_weight: Weight for consistency bonus
    """
    score_map = {}
    for c in scored_candidates:
        norm_sql = normalize_sql_fn(c.get('sql', ''))
        if norm_sql:
            score_map[norm_sql] = c

    # First pass: update score_history
    for cand in candidates:
        norm_sql = normalize_sql_fn(cand.get('sql', ''))
        if norm_sql and norm_sql in score_map:
            scored = score_map[norm_sql]
            new_conf = scored.get('confidence', 0)
            new_scores = scored.get('verifier_scores', {})

            if 'score_history' not in cand:
                cand['score_history'] = []
            if 'verifier_history' not in cand:
                cand['verifier_history'] = []

            cand['score_history'].append((new_conf, current_iter))
            cand['verifier_history'].append((new_scores.copy(), current_iter))
            cand['score_count'] = len(cand['score_history'])

            # Targets
            existing_targets = cand.get('targets', [])
            new_target = scored.get('next_target')
            if new_target and new_target not in existing_targets:
                existing_targets.append(new_target)
            cand['targets'] = existing_targets
            cand['next_target'] = new_target

            # Text fields
            for field in ['issues', 'reasoning']:
                if scored.get(field):
                    old_val = cand.get(field, '')
                    new_val = scored[field]
                    if old_val and new_val not in old_val:
                        cand[field] = f"{old_val} | {new_val}"
                    else:
                        cand[field] = new_val

            if 'verifier_raw_response' in scored:
                cand['verifier_raw_response'] = scored['verifier_raw_response']

    # Second pass: compute consistency bonuses
    consistency_bonuses = compute_consistency_bonuses(candidates, consistency_weight)

    # Third pass: compute final confidence
    for cand in candidates:
        if 'score_history' not in cand or not cand['score_history']:
            continue

        result_hash = cand.get('exec_info', {}).get('result_hash')
        bonus = consistency_bonuses.get(result_hash, 0.0) if result_hash else 0.0
        cand['consistency_bonus'] = bonus

        cand['confidence'] = compute_decayed_confidence(
            cand['score_history'], current_iter, gamma, bonus
        )

        decayed_verifier = compute_decayed_verifier_scores(
            cand.get('verifier_history', []), current_iter, gamma
        )
        decayed_verifier['confidence'] = cand['confidence']
        decayed_verifier['consistency_bonus'] = bonus
        cand['verifier_scores'] = decayed_verifier


def mark_invalid_zero(candidates: List[Dict]):
    """Mark all invalid candidates with confidence=0."""
    for cand in candidates:
        if not cand.get('valid', False) and 'confidence' not in cand:
            cand['confidence'] = 0
            cand['verifier_scores'] = {
                'syntax': 0, 'schema': 0, 'logic': 0,
                'completeness': 0, 'confidence': 0
            }
