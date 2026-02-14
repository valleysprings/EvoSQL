"""
Candidate Selection Strategies for Self-Evolve.

Selection Methods:
1. Greedy: Top-K by UCB score (Eq. 9)
2. Uniform: Random / exec-first sampling (for iteration-evolve)
3. Softmax: Softmax over UCB scores (Eq. 10, for lineage-evolve)
"""

import random
from typing import List, Dict, Any, Optional

import numpy as np


# =============================================================================
# Greedy Selection (Top-K by UCB score)
# =============================================================================

def greedy_select(
    candidates: List[Dict],
    k: int,
    valid_only: bool,
) -> List[Dict]:
    """
    Greedy top-K selection by UCB score (Eq. 9).
    """
    if valid_only:
        pool = [c for c in candidates if c.valid]
    else:
        pool = candidates

    if not pool:
        return []

    sorted_pool = sorted(pool, key=lambda x: x.ucb_score, reverse=True)
    return sorted_pool[:k]


# =============================================================================
# Uniform Selection (for Iteration-Evolve)
# =============================================================================

def random_select(
    candidates: List[Any],
    M: int,
    seed: Optional[int],
) -> List[Any]:
    """
    Uniform random sampling from all candidates.

    Args:
        candidates: All candidates to select from
        M: Number to select
        seed: Random seed for reproducibility (from config)

    Returns:
        Selected candidates
    """
    if len(candidates) <= M:
        return candidates

    rng = random.Random(seed)
    return rng.sample(candidates, M)


def exec_first_select(
    candidates: List[Any],
    M: int,
    seed: Optional[int],
) -> List[Any]:
    """
    Select from valid candidates (has_result=True) first.

    Falls back to all candidates if no valid ones exist.

    Args:
        candidates: All candidates to select from
        M: Number to select
        seed: Random seed for reproducibility (from config)

    Returns:
        Selected candidates (prioritizing valid ones)
    """
    # Filter to valid candidates (has_result=True)
    valid_candidates = [
        c for c in candidates
        if c.exec_info.get('has_result', False)
    ]

    # Fallback to all candidates if no valid ones
    if not valid_candidates:
        valid_candidates = candidates

    if len(valid_candidates) <= M:
        return valid_candidates

    rng = random.Random(seed)
    return rng.sample(valid_candidates, M)


def uniform_select(
    candidates: List[Any],
    M: int,
    strategy: str,
    seed: Optional[int],
) -> List[Any]:
    """
    Unified uniform selection with strategy parameter.

    Args:
        candidates: All candidates to select from
        M: Number to select
        strategy: 'random' or 'exec_first' (from config)
        seed: Random seed for reproducibility (from config)

    Returns:
        Selected candidates
    """
    if strategy == 'exec_first':
        return exec_first_select(candidates, M, seed)
    else:
        return random_select(candidates, M, seed)


# =============================================================================
# Group Selection for Mutation (Lineage-Evolve)
# =============================================================================

def softmax_sampling(
    candidates: List[Dict],
    num_groups: int,
    M: int,
    iteration: int,
    T: int,
    seed: int,
    use_linear_decay: bool,
    temperature_start: float,
    temperature_end: float,
    temperature_default: float,
    score_offset: float,
) -> List[List[Dict]]:
    """
    Eq. 10: Sample candidates into groups using softmax over UCB scores.

    P_a = exp(UCB_t(c) / T_b) / Σ exp(UCB_t(c') / T_b)

    After sampling, selection_count is incremented on each unique
    candidate that was selected.

    Args:
        candidates: All scored candidates from pool (with ucb_score already computed)
        num_groups: Number of mutation groups (K // M)
        M: Candidates per group
        iteration: Current iteration (0-indexed, mutation rounds are 1 to T-1)
        T: Total number of iterations
        seed: Random seed for reproducibility
        use_linear_decay: Whether to use linear temperature decay
        temperature_start: Starting temperature for early rounds
        temperature_end: Ending temperature for late rounds
        temperature_default: Default temperature when linear decay disabled
        score_offset: Score offset for numerical stability

    Returns:
        List of groups, each group is list of M candidates
    """
    # Filter candidates for mutation sampling:
    # - Exclude candidates with next_target=None (no SQL generated)
    eligible = []
    candidate_targets = {}
    for cand in candidates:
        next_target = cand.next_target
        if next_target is None:
            continue

        targets = cand.targets
        if not targets:
            if next_target and next_target != 'NONE':
                targets = [next_target]
            elif next_target == 'NONE':
                targets = ['GENERAL']

        if targets:
            candidate_targets[id(cand)] = targets
            eligible.append(cand)

    if not eligible:
        return []

    # Compute temperature (decay factor)
    if use_linear_decay:
        if T <= 2:
            temperature = temperature_start
        else:
            position = (iteration - 1) / (T - 2)
            temperature = temperature_start - (temperature_start - temperature_end) * position
    else:
        temperature = temperature_default

    # Compute softmax over UCB scores (Eq. 10)
    ucb_scores = np.array([c.ucb_score for c in eligible], dtype=np.float64)
    ucb_scores = (ucb_scores + score_offset) / temperature
    ucb_scores = ucb_scores - ucb_scores.max()  # Numerical stability
    probs = np.exp(ucb_scores)
    probs = probs / probs.sum()

    # Sample K candidates with replacement
    K = num_groups * M
    rng = np.random.RandomState(seed + iteration)
    indices = rng.choice(len(eligible), size=K, replace=True, p=probs)
    sampled = [eligible[i] for i in indices]

    # Update selection_count on each unique candidate that was selected
    selected_set = set()
    for cand in sampled:
        cand_id = id(cand)
        if cand_id not in selected_set:
            selected_set.add(cand_id)
            cand.selection_count += 1

    # Split into groups of M
    groups = [sampled[i:i + M] for i in range(0, K, M)]
    return groups
