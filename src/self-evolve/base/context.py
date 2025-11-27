"""
Context and History Management.

Provides functions for managing candidate history and context windows.
"""

from typing import List, Dict, Any, Union
import random


def manage_context_window(
    history: List[List[Any]],
    new_candidates: List[Any],
    context_window: int
) -> List[List[Any]]:
    """
    Manage context window for candidate history.

    Args:
        history: List of candidate pools from previous iterations
        new_candidates: New candidates to add
        context_window: Number of previous iterations to keep
                       - 1: Markovian (only current iteration)
                       - >1: Keep last N iterations
                       - -1: Keep all history

    Returns:
        Updated history
    """
    if context_window == 1:
        # Markovian: only keep current
        return [new_candidates]
    elif context_window == -1:
        # Keep all history
        return history + [new_candidates]
    else:
        # Keep last N iterations
        updated = history + [new_candidates]
        return updated[-context_window:]


def flatten_candidates(history: List[List[Any]]) -> List[Any]:
    """
    Flatten all candidates from history into a single pool.

    Args:
        history: List of candidate lists from multiple iterations

    Returns:
        Flat list of all candidates
    """
    all_candidates = []
    for candidates in history:
        all_candidates.extend(candidates)
    return all_candidates


def uniform_sample(candidates: List[Any], M: int, seed: int = None) -> List[Any]:
    """
    Uniformly sample M candidates from the pool.

    Args:
        candidates: Pool of candidate solutions
        M: Number of candidates to sample
        seed: Random seed for reproducibility

    Returns:
        List of M sampled candidates
    """
    if seed is not None:
        random.seed(seed)

    if len(candidates) <= M:
        return candidates

    return random.sample(candidates, M)
