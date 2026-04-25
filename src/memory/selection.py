"""
Candidate Selection Strategies for Self-Evolve.

Selection Methods:
1. Greedy: Top-K by utility
2. Uniform: Random / exec-first sampling (for self-evolve)
3. Softmax: Softmax over utility scores (Eq. 10, for co-evolve)
"""

import random
from typing import List, Dict, Any, Optional

import numpy as np


# =============================================================================
# Greedy Selection (Top-K by utility)
# =============================================================================

def greedy_select(
    candidates: List[Dict],
    k: int,
    valid_only: bool,
) -> List[Dict]:
    """
    Greedy top-K selection by utility.
    """
    if valid_only:
        pool = [c for c in candidates if c.valid]
    else:
        pool = candidates

    if not pool:
        return []

    sorted_pool = sorted(pool, key=lambda x: x.utility, reverse=True)
    return sorted_pool[:k]


# =============================================================================
# Uniform Selection (for Self-Evolve)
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
    Eq. 10: Sample candidates into groups using softmax over utility scores.

    P_a = exp(U_t(c) / T_b) / Σ exp(U_t(c') / T_b)

    After sampling, selection_count is incremented on each unique
    candidate that was selected.

    Args:
        candidates: All scored candidates from pool (with utility already computed)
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
    # All pool candidates are eligible for selection.
    # Utility scores determine probability (unscored candidates get utility=0 → low prob).
    eligible = list(candidates)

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

    # Compute softmax over utility scores (Eq. 10)
    utility_scores = np.array([c.utility for c in eligible], dtype=np.float64)
    utility_scores = (utility_scores + score_offset) / temperature
    utility_scores = utility_scores - utility_scores.max()  # Numerical stability
    probs = np.exp(utility_scores)
    probs = probs / probs.sum()

    # Sample per group: within each group no replacement, across groups may repeat
    rng = np.random.RandomState(seed + iteration)
    groups = []
    selected_set = set()

    for g in range(num_groups):
        if len(eligible) <= M:
            group = list(eligible)
        else:
            indices = rng.choice(len(eligible), size=M, replace=False, p=probs)
            group = [eligible[i] for i in indices]
        groups.append(group)

        # Update selection_count on each unique candidate
        for cand in group:
            cand_id = id(cand)
            if cand_id not in selected_set:
                selected_set.add(cand_id)
                cand.selection_count += 1

    return groups


def sample_top_k_candidates(
    candidates: List[Dict],
    top_k: int,
    M: int,
    seed: Optional[int],
    temperature: float,
    score_offset: float,
) -> List[Dict]:
    """
    Sample the final pi* subset from the top-k utility-ranked candidates.

    Sampling is without replacement and uses softmax over utility restricted to
    the top-k candidate set.
    """
    if not candidates or top_k <= 0 or M <= 0:
        return []

    top_candidates = sorted(
        candidates,
        key=lambda cand: cand.utility,
        reverse=True,
    )[:top_k]

    if len(top_candidates) <= M:
        return top_candidates

    scaled_temperature = max(temperature, 1e-8)
    utilities = np.array([c.utility for c in top_candidates], dtype=np.float64)
    utilities = (utilities + score_offset) / scaled_temperature
    utilities = utilities - utilities.max()
    probs = np.exp(utilities)
    probs = probs / probs.sum()

    rng = np.random.RandomState(seed)
    indices = rng.choice(len(top_candidates), size=M, replace=False, p=probs)
    return [top_candidates[i] for i in indices]
