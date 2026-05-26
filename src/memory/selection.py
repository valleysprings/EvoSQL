"""
Candidate Selection Strategies.

Selection Methods:
1. Greedy: Top-K by utility
2. Uniform: Random / exec-first sampling (for self-evolve)
3. Uniform Clusters: Uniform sampling from execution result clusters
4. Softmax: Softmax over utility scores (for co-evolve)
5. Softmax Clusters: Softmax over execution result clusters

Critic Modes (6 options):
1. **No group** (use_group_critic=False):
   - Score each SQL candidate individually (one LLM call per candidate)
   - Template: SCORE_AND_TARGET_TEMPLATE_NO_GT

2. **Group** (use_group_critic=True, use_cluster_mode=False):
   - Score all candidates together in one prompt (one LLM call per problem)
   - Template: GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_1_SCORE or _4_SCORE
   - All candidates scored individually within the batch

3. **Group cluster no score** (critic_clusters() function):
   - Filter/eliminate wrong clusters without scoring (one LLM call per problem)
   - Template: CLUSTER_CRITIC_TEMPLATE
   - Returns surviving clusters ranked by confidence (no numeric scores)

4. **Group cluster score** (use_group_critic=True, use_cluster_mode=True):
   - Score cluster representatives only, propagate to members (one LLM call per problem)
   - Template: GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_1_SCORE or _4_SCORE
   - Reduces scoring calls when many candidates have identical execution results

5. **Pairwise reward** (pairwise_reward.enabled=True, use_cluster_mode=False):
   - Rerank candidates using a trained reward model
   - Can be combined with any of the above critic modes
   - Provides additional signal for candidate selection

6. **Pairwise reward cluster** (pairwise_reward.enabled=True, use_cluster_mode=True):
   - Rerank cluster representatives using reward model
   - Reduces randomness by grouping identical execution results
   - Combines cluster efficiency with reward model signal

Selection Functions:
- uniform_cluster_sampling: Uniform sampling from clusters (for self-evolve)
- softmax_sampling: Softmax over individual candidates (for co-evolve)
- softmax_sampling_clusters: Softmax over clusters (for co-evolve cluster mode)
"""

import random
from typing import List, Dict, Any, Optional

import numpy as np


def _candidate_diversity_key(cand: Any) -> tuple:
    try:
        from memory.score import execution_cluster_key
        key = execution_cluster_key(cand)
        if key is not None:
            return key
    except Exception:
        pass
    sql = (getattr(cand, 'sql', '') or '').strip()
    return ('sql', sql)


def attach_cluster_sqls(rep: Any, cluster_members: List[Any]) -> Any:
    """Attach de-duplicated SQL variants from a cluster to its representative."""
    seen = set()
    sqls = []
    ordered_members = [rep] + sorted(
        [c for c in cluster_members if c is not rep],
        key=lambda c: getattr(c, 'created_iter', 0),
        reverse=True,
    )
    for cand in ordered_members:
        sql = (getattr(cand, 'sql', '') or '').strip()
        if not sql or sql in seen:
            continue
        seen.add(sql)
        sqls.append(sql)

    setattr(rep, 'cluster_sqls', sqls)
    setattr(rep, 'cluster_size', len(cluster_members))
    return rep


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
# Cluster-Based Selection (for cluster mode)
# =============================================================================

def uniform_cluster_sampling(
    candidates: List[Any],
    M: int,
    seed: Optional[int],
    strategy: str = 'random',
) -> List[Any]:
    """
    Uniform sampling from execution-outcome clusters (for self-evolve cluster mode).

    Groups candidates by execution outcome, then uniformly samples M clusters.
    Returns one representative per selected cluster.

    Args:
        candidates: All candidates to select from
        M: Number of clusters to select
        seed: Random seed for reproducibility
        strategy: 'random' (all valid) or 'exec_first' (has_result=True only)

    Returns:
        List of M cluster representatives (or all if fewer than M clusters)
    """
    from collections import defaultdict

    # Filter candidates based on strategy
    if strategy == 'exec_first':
        pool = [c for c in candidates if c.exec_info.get('has_result', False)]
        if not pool:
            pool = candidates
    else:
        pool = candidates

    # Group by execution outcome, including error/empty/timeout clusters.
    from memory.score import execution_cluster_key
    clusters = defaultdict(list)
    for c in pool:
        key = execution_cluster_key(c)
        if key is not None:
            clusters[key].append(c)

    if not clusters:
        return random_select(pool, M, seed)

    # Get one representative per cluster (most recent)
    cluster_reps = []
    for cluster_members in clusters.values():
        rep = max(cluster_members, key=lambda c: c.created_iter)
        cluster_reps.append(attach_cluster_sqls(rep, cluster_members))

    # Uniform sampling from clusters
    if len(cluster_reps) <= M:
        return cluster_reps

    rng = random.Random(seed)
    return rng.sample(cluster_reps, M)


def softmax_sampling_clusters(
    candidates: List[Dict],
    M: int,
    iteration: int,
    T: int,
    seed: int,
    use_linear_decay: bool,
    temperature_start: float,
    temperature_end: float,
    temperature_default: float,
    score_offset: float,
) -> List[Dict]:
    """
    **Cluster Sampling Mode**: Sample M clusters (not M candidates) using softmax.

    IMPORTANT: This is DIFFERENT from cluster scoring mode (use_cluster_mode in critic.py):
    - Cluster scoring mode: Reduces LLM calls by scoring only cluster representatives
    - Cluster sampling mode (this function): Samples M clusters instead of M candidates

    Groups candidates by execution outcome, computes cluster-level
    utility (max utility within cluster), applies softmax, and samples M clusters
    without replacement. Each cluster contributes one representative to aggregation.

    Example: 16 candidates → 5 clusters → sample 4 clusters → 4 reps for aggregation
    (vs regular softmax_sampling which samples 4 individual candidates from all 16)

    Args:
        candidates: All scored candidates from pool
        M: Number of clusters to select (NOT number of candidates)
        iteration: Current iteration
        T: Total iterations
        seed: Random seed
        use_linear_decay: Whether to use linear temperature decay
        temperature_start: Starting temperature
        temperature_end: Ending temperature
        temperature_default: Default temperature
        score_offset: Score offset for numerical stability

    Returns:
        List of M cluster representatives (or all if fewer than M clusters)
    """
    from collections import defaultdict

    # Group candidates by execution outcome. This includes invalid/empty/timeout
    # outcomes so cluster-mode mutation can repair them in later rounds.
    from memory.score import execution_cluster_key
    clusters = defaultdict(list)
    for cand in candidates:
        key = execution_cluster_key(cand)
        if key is not None:
            clusters[key].append(cand)

    if not clusters:
        return []

    # Get cluster representatives (max utility within each cluster)
    cluster_reps = []
    for cluster_members in clusters.values():
        rep = max(cluster_members, key=lambda c: c.utility)
        cluster_reps.append(attach_cluster_sqls(rep, cluster_members))

    # If fewer than M clusters, return all
    if len(cluster_reps) <= M:
        return cluster_reps

    # Compute temperature
    if use_linear_decay:
        if T <= 2:
            temperature = temperature_start
        else:
            position = (iteration - 1) / (T - 2)
            temperature = temperature_start - (temperature_start - temperature_end) * position
    else:
        temperature = temperature_default

    # Compute softmax over cluster utilities
    utility_scores = np.array([rep.utility for rep in cluster_reps], dtype=np.float64)
    utility_scores = (utility_scores + score_offset) / temperature
    utility_scores = utility_scores - utility_scores.max()
    probs = np.exp(utility_scores)
    probs = probs / probs.sum()

    # Sample M clusters without replacement
    rng = np.random.RandomState(seed + iteration)
    indices = rng.choice(len(cluster_reps), size=M, replace=False, p=probs)
    selected = [cluster_reps[i] for i in indices]

    # Update selection_count on selected representatives
    for rep in selected:
        rep.selection_count += 1

    return selected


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
    # Utility sampling uses the de-duplicated Q_{<=t}: repeated SQL strings
    # refresh their latest timestamp instead of adding another sample.
    from memory.score import latest_sql_representatives
    eligible = latest_sql_representatives(list(candidates))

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

    all_indices = np.arange(len(eligible))
    for g in range(num_groups):
        if len(eligible) <= M:
            group = list(eligible)
        else:
            sampled_indices = rng.choice(
                all_indices,
                size=len(eligible),
                replace=False,
                p=probs,
            )
            group = []
            seen_group_keys = set()
            duplicate_backfill = []
            for idx in sampled_indices:
                cand = eligible[int(idx)]
                key = _candidate_diversity_key(cand)
                if key in seen_group_keys:
                    duplicate_backfill.append(cand)
                    continue
                seen_group_keys.add(key)
                group.append(cand)
                if len(group) >= M:
                    break
            for cand in duplicate_backfill:
                if len(group) >= M:
                    break
                group.append(cand)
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
