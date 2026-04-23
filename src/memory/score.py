"""
Candidate Score Management — Paper-aligned formulas (Eq. 6–9).

Key concepts:
- Raw score: LLM verifier score (avg of 4 rubrics), set once by critic.py
- Confidence (Eq. 6): -1 for invalid, 0 for empty/TLE, raw_score otherwise
- Utility (Eq. 7): u_t(c) = γ^(t - t(c)) · Conf(c) + λ_cons · Const(c)
- Consistency (Eq. 8): Const(c) = log(1 + |{c' ∈ Pt : Exec(c')=Exec(c), Conf(c') ≥ s0}|)
- UCB (Eq. 9): UCB_t(c) = u_t(c) + κ · sqrt(log(1+t) / (1+χ_t(c)))

Design: Each candidate is scored exactly once by the critic. raw_score and
verifier_scores are set directly on the Candidate object by critic.py.
This module only computes the dynamic scores (confidence → utility → ucb)
which change each round due to temporal decay and consistency updates.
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


# =============================================================================
# Eq. 8: Consistency Score
# =============================================================================

def compute_consistency_bonuses(
    candidates: List["Candidate"],
    conf_threshold: float = 5.0,
) -> Dict[str, float]:
    """
    Eq. 8: Const(c) = log(1 + |{c' ∈ Pt : Exec(c')=Exec(c), Conf(c') ≥ s0}|)

    Counts how many candidates share the same execution result AND have
    confidence ≥ conf_threshold (s0). Returns a dict mapping result_hash
    to the log-bonus.

    Args:
        candidates: All candidates in the pool
        conf_threshold: s0 — minimum confidence to count toward consistency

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
        if c.confidence >= conf_threshold:
            hash_counts[result_hash] += 1

    return {
        h: math.log(1 + count)
        for h, count in hash_counts.items()
    }

# =============================================================================
# Eq. 9: UCB Score
# =============================================================================

def compute_ucb_score(
    utility: float,
    selection_count: int,
    current_iter: int,
    kappa: float = 1.0,
) -> float:
    """
    Eq. 9: UCB_t(c) = u_t(c) + κ · sqrt(log(1+t) / (1+χ_t(c)))

    Args:
        utility: u_t(c) from Eq. 7
        selection_count: χ_t(c) — times this candidate was selected for mutation
        current_iter: t — current iteration
        kappa: κ — exploration coefficient

    Returns:
        UCB_t(c)
    """
    exploration = kappa * math.sqrt(
        math.log(1 + current_iter) / (1 + selection_count)
    )
    return utility + exploration


# =============================================================================
# Main update entry point: Full UCB pipeline (Eq. 6→8→7→9)
# =============================================================================

def update_candidate_scores(
    candidates: List["Candidate"],
    scored_candidates: List["Candidate"],
    current_iter: int,
    normalize_sql_fn,
    gamma: float = 0.9,
    consistency_weight: float = 0.5,
    ucb_kappa: float = 1.0,
    conf_threshold: float = 5.0,
):
    """
    Compute UCB scores for all candidates (Eq. 6→8→7→9).

    scored_candidates are the newly scored candidates from this round
    (same objects as in pool.candidates, with raw_score/verifier_scores
    already set by critic.py). We just mark them as scored.

    Then recompute dynamic scores for ALL scored candidates:
    - Eq. 6: Conf(c) from raw_score + exec_info
    - Eq. 8: Consistency bonus across pool
    - Eq. 7: Utility with temporal decay
    - Eq. 9: UCB with exploration term

    Args:
        candidates: All pool candidates
        scored_candidates: Newly scored candidates (subset of candidates)
        current_iter: Current iteration
        normalize_sql_fn: SQL normalization function (unused, kept for API compat)
        gamma: γ decay factor
        consistency_weight: λ_cons for Eq. 7
        ucb_kappa: κ exploration coefficient for Eq. 9
        conf_threshold: s0 minimum confidence for consistency count (Eq. 8)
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
    consistency_bonuses = compute_consistency_bonuses(candidates, conf_threshold)

    # === Pass 4: Eq. 7 + Eq. 9 — Utility and UCB ===
    for cand in candidates:
        if cand.score_count == 0:
            continue

        result_hash = cand.exec_info.get('result_hash')
        cons_bonus = consistency_bonuses.get(result_hash, 0.0) if result_hash else 0.0
        cand.consistency_bonus = cons_bonus

        cand.utility = compute_utility(
            conf=cand.confidence,
            created_iter=cand.created_iter,
            current_iter=current_iter,
            gamma=gamma,
            consistency_bonus=cons_bonus,
            lambda_cons=consistency_weight,
        )

        cand.ucb_score = compute_ucb_score(
            utility=cand.utility,
            selection_count=cand.selection_count,
            current_iter=current_iter,
            kappa=ucb_kappa,
        )


# =============================================================================
# Experience Scoring (for adaptive mode)
# =============================================================================

def update_experience_scores(
    experience_list: List[Dict],
    score_results: List[Dict],
) -> int:
    """
    Update experience scores from LLM scoring results.

    Args:
        experience_list: List of experience dicts to update
        score_results: List of dicts with 'id' and 'usefulness' keys

    Returns:
        Number of experience items scored
    """
    total_scored = 0
    for score_info in score_results:
        exp_id = score_info.get('id', 0) - 1  # 1-indexed to 0-indexed
        if 0 <= exp_id < len(experience_list):
            experience_list[exp_id]['score'] = score_info.get('usefulness', 5)
            total_scored += 1
    return total_scored

