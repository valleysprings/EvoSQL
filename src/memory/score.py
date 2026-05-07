"""
Candidate score management for confidence, consistency, and utility.

Key concepts:
- Raw score: LLM verifier score, set once by critic.py
- Confidence (Eq. 6): -1 for invalid, 0 for empty/TLE, raw_score otherwise
- Utility: confidence mapped from 0-10 to 0-1 for valid candidates, plus
  optional temporal decay and consistency bonus
- Consistency (Eq. 8): Cons(c) = log(1 + |{c' ∈ Pt : Exec(c')=Exec(c), Conf(c') ≥ tau}|)

Design: Each candidate is scored exactly once by the critic. raw_score and
verifier_scores are set directly on the Candidate object by critic.py.
This module recomputes the dynamic scores (confidence → utility) each round
as temporal decay and consistency bonuses change over time.
"""

import math
from typing import List, Dict
from collections import Counter

from base.structures import Candidate


# =============================================================================
# Eq. 6: Confidence
# =============================================================================

def compute_confidence(exec_info: Dict, raw_score: float = 0.0) -> float:
    """
    Eq. 6: Conf(c) based on execution status.

        Conf(c) = -1,        if e ∈ E_invalid (syntax/schema errors)
                   0,         if e ∈ {∅, TLE}
                   s_raw(c),  otherwise

    Args:
        exec_info: Candidate execution info dict
        raw_score: s_raw(c) from LLM verifier (used when execution is valid)

    Returns:
        Conf(c)
    """
    is_syntax_valid = exec_info.get('syntax_valid', False)
    has_result = exec_info.get('has_result', False)
    is_timeout = exec_info.get('timeout', False)

    if not is_syntax_valid:
        return -1.0  # syntax/schema error
    if is_timeout or not has_result:
        return 0.0   # TLE or empty result
    return raw_score  # valid execution → use LLM score


# =============================================================================
# Eq. 7: Utility
# =============================================================================

def compute_utility(
    conf: float,
    created_iter: int,
    current_iter: int,
    gamma: float,
    consistency_bonus: float,
    lambda_cons: float = 1.0,
) -> float:
    """
    Eq. 7: u_t(c) = γ^(t - t(c)) · Conf(c) + λ_cons · Const(c)

    Args:
        conf: Conf(c) from Eq. 6
        created_iter: t(c) — iteration when candidate was first generated
        current_iter: t — current iteration
        gamma: γ — temporal decay factor
        consistency_bonus: Const(c) — consistency score from Eq. 8
        lambda_cons: λ_cons — weight for consistency term

    Returns:
        u_t(c)
    """
    time_diff = max(current_iter - created_iter, 0)
    decayed_conf = (gamma ** time_diff) * conf
    return decayed_conf + lambda_cons * consistency_bonus


def normalize_valid_confidences(candidates: List["Candidate"]) -> Dict[int, float]:
    """
    Map valid candidates' confidence scores from 0-10 to [0, 1].

    Invalid/error/empty/timeout candidates are intentionally excluded; their
    utility is assigned directly from execution status and is not remapped.
    """
    valid_scored = [
        c for c in candidates
        if c.score_count > 0 and c.valid
    ]
    if not valid_scored:
        return {}

    return {
        id(c): min(1.0, max(0.0, float(c.confidence) / 10.0))
        for c in valid_scored
    }


# =============================================================================
# Eq. 8: Consistency Score
# =============================================================================

def compute_consistency_bonuses(
    candidates: List["Candidate"],
    tau: float = 5.0,
) -> Dict[str, float]:
    """
    Eq. 8: Cons(c) = log(1 + |{c' ∈ Pt : Exec(c')=Exec(c), Conf(c') ≥ tau}|)

    Counts how many candidates share the same execution result AND have
    confidence ≥ tau. Returns a dict mapping result_hash
    to the log-bonus.

    Args:
        candidates: All candidates in the pool
        tau: Minimum confidence to count toward consistency

    Returns:
        Dict mapping result_hash -> Const(c)
    """
    hash_counts: Counter = Counter()
    for c in candidates:
        if not c.valid:
            continue
        result_hash = c.exec_info.get('result_hash')
        if result_hash is None:
            continue
        if c.confidence >= tau:
            hash_counts[result_hash] += 1

    return {
        h: math.log(1 + count)
        for h, count in hash_counts.items()
    }


# =============================================================================
# Main update entry point: confidence → consistency → utility
# =============================================================================

def update_candidate_scores(
    candidates: List["Candidate"],
    scored_candidates: List["Candidate"],
    current_iter: int,
    normalize_sql_fn,
    gamma: float = 0.9,
    consistency_weight: float = 1.0,
    tau: float = 5.0,
):
    """
    Compute utility scores for all candidates (Eq. 6→8→7).

    scored_candidates are the newly scored candidates from this round
    (same objects as in pool.candidates, with raw_score/verifier_scores
    already set by critic.py). We just mark them as scored.

    Then recompute dynamic scores for ALL scored candidates:
    - Eq. 6: Conf(c) from raw_score + exec_info
    - Eq. 8: Consistency bonus across pool
    - Utility: normalized valid confidence with temporal decay

    Args:
        candidates: All pool candidates
        scored_candidates: Newly scored candidates (subset of candidates)
        current_iter: Current iteration
        normalize_sql_fn: SQL normalization function (unused, kept for API compat)
        gamma: γ decay factor
        consistency_weight: λ_cons for Eq. 7
        tau: Minimum confidence for consistency count (Eq. 8)
    """
    # === Pass 1: Mark newly scored candidates ===
    for cand in scored_candidates:
        if cand.raw_score > 0 or cand.verifier_scores:
            cand.score_count = 1

    # === Pass 2: Eq. 6 — Confidence for all scored candidates ===
    for cand in candidates:
        if cand.score_count == 0:
            continue
        cand.confidence = compute_confidence(cand.exec_info, raw_score=cand.raw_score)

    # === Pass 3: Eq. 8 — Consistency bonuses ===
    consistency_bonuses = compute_consistency_bonuses(candidates, tau)
    normalized_utilities = normalize_valid_confidences(candidates)

    # === Pass 4: Utility ===
    for cand in candidates:
        if cand.score_count == 0:
            continue

        result_hash = cand.exec_info.get('result_hash')
        cons_bonus = consistency_bonuses.get(result_hash, 0.0) if result_hash else 0.0
        cand.consistency_bonus = cons_bonus

        if not cand.valid:
            cand.utility = cand.confidence
            continue

        cand.utility = compute_utility(
            conf=normalized_utilities.get(id(cand), 0.5),
            created_iter=cand.created_iter,
            current_iter=current_iter,
            gamma=gamma,
            consistency_bonus=cons_bonus,
            lambda_cons=consistency_weight,
        )


# =============================================================================
# Cluster-based Selection (Execution Equivalence Clustering)
# =============================================================================

def get_top_clusters(
    candidates: List["Candidate"],
    top_m: int,
) -> List["Candidate"]:
    """
    Group valid candidates by result_hash, return one representative per cluster.

    Clusters are ranked by size (most-voted result first). Within each cluster,
    the representative is the candidate with the highest utility score.

    Args:
        candidates: All pool candidates
        top_m: Number of clusters (top-M) to return

    Returns:
        List of up to top_m representative candidates, one per cluster,
        ordered by cluster size descending.
    """
    from collections import defaultdict

    clusters: dict = defaultdict(list)
    for c in candidates:
        if not c.valid:
            continue
        result_hash = c.exec_info.get('result_hash')
        if result_hash is None:
            continue
        clusters[result_hash].append(c)

    if not clusters:
        return []

    # Sort clusters by size desc, then pick best-utility representative
    sorted_clusters = sorted(clusters.values(), key=len, reverse=True)
    reps = []
    for cluster in sorted_clusters[:top_m]:
        rep = max(cluster, key=lambda c: c.utility)
        reps.append(rep)
    return reps


def get_all_clusters(
    candidates: List["Candidate"],
) -> tuple:
    """
    Group valid candidates by result_hash, return all cluster reps + sizes.

    Returns:
        (reps, sizes): reps sorted by cluster size desc, sizes = cluster counts.
    """
    from collections import defaultdict
    clusters: dict = defaultdict(list)
    for c in candidates:
        if not c.valid:
            continue
        result_hash = c.exec_info.get('result_hash')
        if result_hash is None:
            continue
        clusters[result_hash].append(c)
    if not clusters:
        return [], []
    sorted_clusters = sorted(clusters.values(), key=len, reverse=True)
    reps, sizes = [], []
    for cluster in sorted_clusters:
        reps.append(max(cluster, key=lambda c: c.utility))
        sizes.append(len(cluster))
    return reps, sizes


# =============================================================================
# Experience Scoring (for adaptive mode)
# =============================================================================

# def update_experience_scores(
#     experience_list: List[Dict],
#     score_results: List[Dict],
# ) -> int:
#     """
#     Update experience scores from LLM scoring results.

#     Args:
#         experience_list: List of experience dicts to update
#         score_results: List of dicts with 'id' and 'usefulness' keys

#     Returns:
#         Number of experience items scored
#     """
#     total_scored = 0
#     for score_info in score_results:
#         exp_id = score_info.get('id', 0) - 1  # 1-indexed to 0-indexed
#         if 0 <= exp_id < len(experience_list):
#             experience_list[exp_id]['score'] = score_info.get('usefulness', 5)
#             total_scored += 1
#     return total_scored
