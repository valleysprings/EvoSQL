"""
Candidate Selection Strategies for Self-Evolve.

This module provides unified selection methods for both iteration-evolve and
lineage-evolve. All selection logic is centralized here for consistency.

Selection Methods:
1. Greedy Selection:
   - greedy_select: Top-K by confidence score

2. Uniform Selection (for iteration-evolve):
   - random_select: Uniform random sampling
   - exec_first_select: Prioritize valid execution results

3. Softmax Group Selection (for lineage-evolve):
   - group_candidates_for_mutation: Sample into groups with optional linear decay
"""

import random
from typing import List, Dict, Any, Optional, Callable

import numpy as np


# =============================================================================
# Greedy Selection (Top-K by score)
# =============================================================================

def greedy_select(
    candidates: List[Dict],
    k: int,
    valid_only: bool = True,
) -> List[Dict]:
    """
    Greedy top-K selection by confidence score.

    Args:
        candidates: All candidates with confidence scores
        k: Number to select
        valid_only: Only consider valid candidates

    Returns:
        Top-K candidates sorted by confidence (descending)
    """
    if valid_only:
        pool = [c for c in candidates if c.get('valid', False)]
    else:
        pool = candidates

    if not pool:
        return []

    # Sort by confidence (already normalized in candidate_score.py)
    sorted_pool = sorted(pool, key=lambda x: x.get('confidence', 0), reverse=True)
    return sorted_pool[:k]


# =============================================================================
# Uniform Selection (for Iteration-Evolve)
# =============================================================================

def random_select(
    candidates: List[Any],
    M: int,
    seed: Optional[int] = None,
) -> List[Any]:
    """
    Uniform random sampling from all candidates.

    Args:
        candidates: All candidates to select from
        M: Number to select
        seed: Random seed for reproducibility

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
    seed: Optional[int] = None,
) -> List[Any]:
    """
    Select from valid candidates (has_result=True) first.

    Falls back to all candidates if no valid ones exist.

    Args:
        candidates: All candidates to select from
        M: Number to select
        seed: Random seed for reproducibility

    Returns:
        Selected candidates (prioritizing valid ones)
    """
    # Filter to valid candidates (has_result=True)
    valid_candidates = [
        c for c in candidates
        if isinstance(c, dict) and c.get('exec_info', {}).get('has_result', False)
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
    strategy: str = 'random',
    seed: Optional[int] = None,
) -> List[Any]:
    """
    Unified uniform selection with strategy parameter.

    Args:
        candidates: All candidates to select from
        M: Number to select
        strategy: 'random' or 'exec_first'
        seed: Random seed for reproducibility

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

def group_candidates_for_mutation(
    candidates: List[Dict],
    num_groups: int,
    M: int = 4,
    iteration: int = 1,
    T: int = 4,
    seed: int = 42,
    consistency_bonuses: Optional[Dict[str, float]] = None,
    use_decay: bool = True,
) -> List[List[Dict]]:
    """
    Sample candidates into groups using softmax sampling.

    Strategy:
    1. Filter: exclude candidates without next_target
    2. Softmax with optional linear decay: early rounds more uniform (explore), later rounds sharper (exploit)
    3. Sample: draw M candidates per group (without replacement across groups)

    Linear decay formula (when use_decay=True, T=4 means 3 mutation rounds at iteration 1,2,3):
    - decay = 10 at early (uniform exploration)
    - decay = 2.5 at late (sharp exploitation)
    - Linear interpolation: decay = 10 - 7.5 * (iteration - 1) / (T - 2)

    Args:
        candidates: All scored candidates from pool
        num_groups: Number of mutation groups (K // M)
        M: Candidates per group
        iteration: Current iteration (0-indexed, mutation rounds are 1 to T-1)
        T: Total number of iterations
        seed: Random seed for reproducibility
        consistency_bonuses: Optional dict mapping result_hash -> bonus value
        use_decay: Whether to use linear decay (default True)

    Returns:
        List of groups, each group is list of M candidates
    """
    # Filter candidates for mutation sampling:
    # - Exclude candidates with next_target=None (no SQL generated)
    # - Include conf=0 candidates if they have a target (syntax error/empty result)
    eligible = []
    for cand in candidates:
        next_target = cand.get('next_target')
        if next_target is None:
            continue

        targets = cand.get('targets', [])
        if not targets:
            if next_target and next_target != 'NONE':
                targets = [next_target]
            elif next_target == 'NONE':
                targets = ['GENERAL']  # NONE still needs mutation

        if targets:
            cand['_targets'] = targets
            eligible.append(cand)

    if not eligible:
        return []

    # Softmax sampling from pool
    groups = []
    remaining = eligible.copy()

    # Compute decay factor
    if use_decay:
        # Linear decay: early rounds more uniform (explore), late rounds sharper (exploit)
        if T <= 2:
            decay_factor = 10.0  # Edge case: only 1 mutation round
        else:
            position = (iteration - 1) / (T - 2)
            decay_factor = 10.0 - 7.5 * position  # Linear: 10 → 2.5
    else:
        decay_factor = 1.0  # No decay, sharpest softmax

    # Deterministic seed: seed + iteration for reproducibility
    rng = np.random.RandomState(seed + iteration)

    for group_idx in range(num_groups):
        if len(remaining) == 0:
            break

        sample_size = min(M, len(remaining))

        # Compute softmax probabilities
        if consistency_bonuses:
            scores = []
            for c in remaining:
                base_conf = c.get('confidence', 0)
                result_hash = c.get('exec_info', {}).get('result_hash')
                bonus = consistency_bonuses.get(result_hash, 0.0) if result_hash else 0.0
                scores.append(base_conf + bonus)
            scores = np.array(scores, dtype=np.float64)
        else:
            scores = np.array([c.get('confidence', 0) for c in remaining], dtype=np.float64)

        scores = (scores + 0.1) / decay_factor
        scores = scores - scores.max()  # Numerical stability
        probs = np.exp(scores)
        probs = probs / probs.sum()

        # Sample candidates without replacement
        indices = rng.choice(len(remaining), size=sample_size, replace=False, p=probs)

        # Collect group and remove from pool
        group = [remaining[i] for i in sorted(indices, reverse=True)]
        groups.append(group)

        # Remove sampled
        for i in sorted(indices, reverse=True):
            remaining.pop(i)

    return groups
