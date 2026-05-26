"""
Candidate score management for confidence, consistency, and utility.

Key concepts:
- Raw score: LLM verifier score, averaged across duplicate SQL candidates
- Confidence (Eq. 6): -1 for invalid, 0 for empty/TLE, raw_score otherwise
- Utility: confidence divided/clamped by configurable critic bounds for valid candidates, plus
  optional temporal decay and consistency bonus
- Consistency (Eq. 8): Cons(c) = log(1 + |{c' ∈ Pt : Exec(c')=Exec(c), Conf(c') ≥ tau}|)

Design: Each candidate is scored exactly once by the critic. This module first
averages raw_score/verifier_scores for duplicate SQL candidates, keeps the
latest valid issue, then recomputes dynamic scores (confidence → utility) each
round as temporal decay and consistency bonuses change over time.
"""

import math
from typing import List, Dict
from collections import Counter, defaultdict

from base.structures import Candidate
from utils.parser.args import get_nested, load_yaml_config


ISSUE_STACK_SEPARATOR = "\n\n"
MISSING_CRITIC_EVAL_PREFIX = "missing critic evaluation"
EMPTY_SQL_KEY = "<empty-sql>"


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
    updated_iter: int,
    current_iter: int,
    gamma: float,
    consistency_bonus: float,
    lambda_cons: float = 1.0,
) -> float:
    """
    Eq. 7: u_t(c) = γ^(t - t_update(c)) · Conf(c) + λ_cons · Const(c)

    Args:
        conf: Conf(c) from Eq. 6
        updated_iter: t' — latest occurrence timestamp for this SQL
        current_iter: t — current iteration
        gamma: γ — temporal decay factor
        consistency_bonus: Const(c) — consistency score from Eq. 8
        lambda_cons: λ_cons — weight for consistency term

    Returns:
        u_t(c)
    """
    time_diff = max(current_iter - updated_iter, 0)
    decayed_conf = (gamma ** time_diff) * conf
    return decayed_conf + lambda_cons * consistency_bonus


def _get_confidence_normalization_scale() -> float:
    """Read the critic confidence divisor for valid non-empty scores."""
    scale = float(get_nested(
        load_yaml_config(),
        'critic',
        'confidence_normalization_scale',
        default=10.0,
    ))
    return scale if scale > 0 else 10.0


def _get_valid_confidence_normalization_bounds() -> tuple:
    """Read clamp bounds for normalized valid non-empty confidence."""
    config = load_yaml_config()
    lower = float(get_nested(
        config,
        'critic',
        'valid_confidence_normalization_min',
        default=0.0,
    ))
    upper = float(get_nested(
        config,
        'critic',
        'valid_confidence_normalization_max',
        default=1.0,
    ))
    if upper < lower:
        lower, upper = upper, lower
    return lower, upper


def normalize_valid_confidences(candidates: List["Candidate"]) -> Dict[int, float]:
    """
    Map valid candidates' confidence scores with configured divisor/clamp bounds.

    Invalid/error/empty/timeout candidates are intentionally excluded; their
    utility is assigned directly from execution status and is not remapped.
    """
    valid_scored = [
        c for c in candidates
        if c.score_count > 0 and c.valid
    ]
    if not valid_scored:
        return {}

    scale = _get_confidence_normalization_scale()
    valid_min, valid_max = _get_valid_confidence_normalization_bounds()
    return {
        id(c): min(valid_max, max(valid_min, float(c.confidence) / scale))
        for c in valid_scored
    }


# =============================================================================
# Eq. 8: Consistency Score
# =============================================================================

def _normalized_sql_key(candidate: "Candidate", normalize_sql_fn=None) -> str:
    sql = (getattr(candidate, 'sql', '') or '').strip()
    if not sql:
        return EMPTY_SQL_KEY
    return normalize_sql_fn(sql) if normalize_sql_fn else ' '.join(sql.lower().split())


def group_candidates_by_sql(candidates: List["Candidate"], normalize_sql_fn=None) -> Dict[str, List["Candidate"]]:
    """Group candidates by normalized SQL text."""
    by_sql = defaultdict(list)
    for cand in candidates:
        key = _normalized_sql_key(cand, normalize_sql_fn)
        if key:
            by_sql[key].append(cand)
    return by_sql


def latest_sql_representatives(candidates: List["Candidate"], normalize_sql_fn=None) -> List["Candidate"]:
    """
    Return one candidate per normalized SQL, choosing the latest occurrence.

    This is the concrete Q_{<=t} de-duplication used by utility-based ranking:
    repeated SQL strings refresh their timestamp instead of becoming separate
    candidates.
    """
    reps = []
    for duplicates in group_candidates_by_sql(candidates, normalize_sql_fn).values():
        reps.append(max(duplicates, key=lambda c: getattr(c, 'created_iter', 0)))
    return reps


def latest_sql_occurrence_iters(candidates: List["Candidate"], normalize_sql_fn=None) -> Dict[int, int]:
    """Map each candidate object to the latest occurrence timestamp of its SQL."""
    latest_by_id: Dict[int, int] = {}
    for duplicates in group_candidates_by_sql(candidates, normalize_sql_fn).values():
        latest_iter = max(int(getattr(c, 'created_iter', 0) or 0) for c in duplicates)
        for cand in duplicates:
            latest_by_id[id(cand)] = latest_iter
    return latest_by_id


def compute_consistency_bonuses(
    candidates: List["Candidate"],
    tau: float = 5.0,
    normalize_sql_fn=None,
) -> Dict[str, float]:
    """
    Eq. 8: Cons(c) = log(1 + |{c' ∈ Pt : Exec(c')=Exec(c), Conf(c') ≥ tau}|)

    Counts how many candidates share the same execution result AND have
    confidence ≥ tau. Returns a dict mapping result_hash
    to the log-bonus.

    Args:
        candidates: All candidates in the pool, de-duplicated by SQL before counting
        tau: Minimum confidence to count toward consistency

    Returns:
        Dict mapping result_hash -> Const(c)
    """
    hash_counts: Counter = Counter()
    for c in latest_sql_representatives(candidates, normalize_sql_fn):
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
# Duplicate SQL Score Aggregation
# =============================================================================

def _clean_issue_parts(issue: str) -> List[str]:
    """Split an existing issue stack into stable, non-empty issue strings."""
    if not issue:
        return []
    parts = []
    for part in str(issue).split(ISSUE_STACK_SEPARATOR):
        text = part.strip()
        if text and text.lower() != 'none':
            parts.append(text)
    return parts


def _is_missing_critic_eval_issue(issue: str) -> bool:
    """Return True when an issue string is only the parse-missing fallback."""
    parts = _clean_issue_parts(issue)
    return bool(parts) and all(
        part.lower().startswith(MISSING_CRITIC_EVAL_PREFIX)
        for part in parts
    )


def latest_valid_issue(issue: str) -> str:
    """Pick the newest usable issue from a possibly stacked issue string."""
    for part in reversed(_clean_issue_parts(issue)):
        if not part.lower().startswith(MISSING_CRITIC_EVAL_PREFIX):
            return part
    return ""


def _average_duplicate_sql_scores(candidates: List["Candidate"], normalize_sql_fn) -> None:
    """
    Keep duplicate SQL candidates in history but share one aggregate score.

    For the same normalized SQL:
    - raw_score becomes the average over all scored duplicate candidates
    - verifier_scores averages each numeric rubric independently
    - issues use the latest valid duplicate issue, avoiding unbounded stacks
    """
    by_sql = group_candidates_by_sql(candidates, normalize_sql_fn)

    for duplicates in by_sql.values():
        scored_duplicates = [c for c in duplicates if c.score_count > 0]
        if len(scored_duplicates) <= 0:
            continue

        score_sources = [
            c for c in scored_duplicates
            if not _is_missing_critic_eval_issue(getattr(c, 'issues', '') or '')
        ]
        if not score_sources:
            score_sources = scored_duplicates

        raw_scores = [float(c.raw_score) for c in score_sources if c.raw_score is not None]
        if raw_scores:
            avg_raw = sum(raw_scores) / len(raw_scores)
            for cand in duplicates:
                cand.raw_score = avg_raw

        latest_update_iter = max(
            int(getattr(c, 'updated_iter', getattr(c, 'created_iter', 0)) or 0)
            for c in score_sources
        )
        for cand in duplicates:
            cand.score_count = 1
            cand.updated_iter = latest_update_iter

        score_sums = defaultdict(float)
        score_counts = Counter()
        latest_issue = ""
        for cand in score_sources:
            scores = getattr(cand, 'verifier_scores', None) or {}
            for key, value in scores.items():
                try:
                    score_sums[str(key)] += float(value)
                    score_counts[str(key)] += 1
                except (TypeError, ValueError):
                    continue
        if score_counts:
            averaged_scores = {
                key: score_sums[key] / score_counts[key]
                for key in score_counts
            }
            for cand in duplicates:
                cand.verifier_scores = dict(averaged_scores)

        for cand in score_sources:
            issue = latest_valid_issue(getattr(cand, 'issues', '') or '')
            if issue:
                latest_issue = issue
        if latest_issue:
            for cand in duplicates:
                cand.issues = latest_issue
        elif score_sources is not duplicates:
            for cand in duplicates:
                cand.issues = ''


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
    consistency_bonus_cap: float = None,
    consistency_bonus_require_tau_recipient: bool = False,
):
    """
    Compute utility scores for all candidates (Eq. 6→8→7).

    scored_candidates are the newly scored candidates from this round
    (same objects as in pool.candidates, with raw_score/verifier_scores
    already set by critic.py). We mark them as scored, then average duplicate
    SQL scores across all scored pool candidates.

    Then recompute dynamic scores for ALL scored candidates:
    - Duplicate SQL: average raw_score/verifier_scores and keep latest valid issue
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
        if cand.raw_score > 0 or cand.verifier_scores or cand.score_count > 0:
            cand.score_count = 1
            cand.updated_iter = current_iter

    # === Pass 2: Aggregate duplicate SQL raw/verifier scores ===
    _average_duplicate_sql_scores(candidates, normalize_sql_fn)

    # === Pass 3: Eq. 6 — Confidence for all scored candidates ===
    for cand in candidates:
        if cand.score_count == 0:
            continue
        cand.confidence = compute_confidence(cand.exec_info, raw_score=cand.raw_score)

    # === Pass 4: Eq. 8 — Consistency bonuses ===
    consistency_bonuses = compute_consistency_bonuses(candidates, tau, normalize_sql_fn)
    latest_occurrence_iters = latest_sql_occurrence_iters(candidates, normalize_sql_fn)
    normalized_utilities = normalize_valid_confidences(candidates)

    # === Pass 5: Utility ===
    for cand in candidates:
        if cand.score_count == 0:
            continue

        result_hash = cand.exec_info.get('result_hash')
        cons_bonus = consistency_bonuses.get(result_hash, 0.0) if result_hash is not None else 0.0
        if consistency_bonus_cap is not None:
            cons_bonus = min(cons_bonus, float(consistency_bonus_cap))
        if consistency_bonus_require_tau_recipient and cand.confidence < tau:
            cons_bonus = 0.0
        cand.consistency_bonus = cons_bonus

        if not cand.valid:
            cand.utility = cand.confidence
            continue

        cand.utility = compute_utility(
            conf=normalized_utilities.get(id(cand), 0.5),
            updated_iter=latest_occurrence_iters.get(
                id(cand),
                getattr(cand, 'created_iter', 0),
            ),
            current_iter=current_iter,
            gamma=gamma,
            consistency_bonus=cons_bonus,
            lambda_cons=consistency_weight,
        )


# =============================================================================
# Cluster-based Selection (Execution Equivalence Clustering)
# =============================================================================

def execution_cluster_key(candidate: "Candidate"):
    """
    Return a stable execution-outcome cluster key.

    Valid non-empty results cluster by result_hash. Empty results, timeouts, and
    execution errors must also form clusters so cluster-mode mutation can repair
    them instead of dropping those problems from later rounds.
    """
    exec_info = getattr(candidate, 'exec_info', None) or {}

    if exec_info.get('timeout', False):
        return ('timeout', str(exec_info.get('error_msg') or 'timeout')[:200])

    syntax_valid = bool(
        exec_info.get(
            'syntax_valid',
            getattr(candidate, 'valid', False) or exec_info.get('has_result', False),
        )
    )
    if not syntax_valid:
        error_msg = str(exec_info.get('error_msg') or 'execution_error')[:200]
        return ('error', error_msg)

    result_hash = exec_info.get('result_hash')
    if exec_info.get('has_result', False):
        if result_hash is not None:
            return ('result', result_hash)
        return ('result_sql', (getattr(candidate, 'sql', '') or '').strip())

    # Syntax-valid but empty result. The executor normally sets result_hash=0.
    return ('empty', result_hash if result_hash is not None else 0)

def get_top_clusters(
    candidates: List["Candidate"],
    top_m: int,
) -> List["Candidate"]:
    """
    Group candidates by execution outcome, return one representative per cluster.

    Clusters include valid non-empty results, empty results, timeouts, and
    execution errors. They are ranked by size (most-voted outcome first).
    Within each cluster, the representative is the candidate with the highest
    utility score.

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
        key = execution_cluster_key(c)
        if key is None:
            continue
        clusters[key].append(c)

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
    Group candidates by execution outcome, return all cluster reps + sizes.

    Returns:
        (reps, sizes): reps sorted by cluster size desc, sizes = cluster counts.
    """
    from collections import defaultdict
    clusters: dict = defaultdict(list)
    for c in candidates:
        key = execution_cluster_key(c)
        if key is None:
            continue
        clusters[key].append(c)
    if not clusters:
        return [], []
    sorted_clusters = sorted(clusters.values(), key=len, reverse=True)
    reps, sizes = [], []
    from memory.selection import attach_cluster_sqls
    for cluster in sorted_clusters:
        reps.append(attach_cluster_sqls(max(cluster, key=lambda c: c.utility), cluster))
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
