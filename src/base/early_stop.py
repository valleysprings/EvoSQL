"""
Two-Level Early Stop Policy for Self-Evolve.

Mechanism 1 — Per-problem consistency:
    Check if the top-k utility-ranked candidates are both sufficiently valid
    and sufficiently consistent among high-confidence results.
    If valid_ratio >= valid_ratio_threshold and the most common high-confidence
    result_hash ratio >= consistency_ratio → early stop.

Mechanism 2 — Global stop:
    If >= (1 - global_active_ratio) of problems have early stopped → terminate.

Usage:
    policy = EarlyStopPolicy(
        consistency_ratio=0.75,
        global_active_ratio=0.1,
    )

    should_stop, reason = policy.should_stop_problem(pool, K)
    if should_stop:
        problem.early_stop = True

    should_terminate, reason = policy.should_terminate_global(problems, iteration, T)
    if should_terminate:
        break
"""

from typing import List, Tuple
from collections import Counter
from dataclasses import dataclass


@dataclass
class EarlyStopPolicy:
    """
    Simplified early stop policy with two mechanisms:
    1. Per-problem consistency-based stopping
    2. Global active ratio termination
    """

    # Per-problem: consistency-based
    consistency_ratio: float = 0.9    # Most common result_hash ratio threshold
    valid_ratio_threshold: float = 0.9
    tau: float = 5.0
    min_rounds: int = 2               # Minimum rounds before early stop kicks in

    # Global: active ratio
    global_active_ratio: float = 0.1  # < 10% active → terminate

    def __post_init__(self):
        """Print configuration summary on initialization."""
        from utils.logger import get_progress_logger
        logger = get_progress_logger()
        logger.info("EarlyStopPolicy Configuration:")
        logger.info(
            f"  Per-problem: consistency_ratio={self.consistency_ratio}, "
            f"valid_ratio_threshold={self.valid_ratio_threshold}, tau={self.tau}, "
            f"min_rounds={self.min_rounds}"
        )
        logger.info(f"  Global: active_ratio={self.global_active_ratio}")

    # =========================================================================
    # Mechanism 1: Per-problem consistency
    # =========================================================================

    def should_stop_problem(
        self,
        pool,  # Pool
        K: int,
    ) -> Tuple[bool, str]:
        """
        Check if a problem should stop evolution based on top-k consistency.

        Uses the current top-k utility-ranked candidates. Early stop requires:
        1. enough valid candidates in top-k
        2. enough high-confidence candidates in top-k
        3. high-confidence candidates to agree on execution result

        Only triggers after min_rounds iterations (so candidates have been
        mutated at least once).

        Args:
            pool: Pool with candidates
            K: Target number of candidates per round

        Returns:
            (should_stop, reason)
        """
        # Need at least min_rounds of evolution
        if pool.current_iter < self.min_rounds:
            return False, f"iter={pool.current_iter} < min_rounds={self.min_rounds}"

        top_k = pool.get_top_k(K, t=pool.current_iter, valid_only=False)
        if not top_k:
            return False, "empty_top_k"

        valid_candidates = [c for c in top_k if c.valid]
        valid_ratio = len(valid_candidates) / len(top_k)
        if valid_ratio < self.valid_ratio_threshold:
            return False, f"valid_ratio={valid_ratio:.1%} < {self.valid_ratio_threshold:.1%}"

        high_conf_candidates = [
            c for c in valid_candidates
            if c.confidence >= self.tau and c.exec_info.get('result_hash') is not None
        ]
        if not high_conf_candidates:
            return False, f"no_high_conf_valid_candidates(tau={self.tau})"

        result_hashes = [c.exec_info.get('result_hash') for c in high_conf_candidates]
        counter = Counter(result_hashes)
        _most_common_hash, consistent_count = counter.most_common(1)[0]
        ratio = consistent_count / len(high_conf_candidates)

        if ratio >= self.consistency_ratio:
            return True, (
                f"valid_ratio={valid_ratio:.1%}, "
                f"consistency={ratio:.1%} (count={consistent_count}/{len(high_conf_candidates)})"
            )

        return False, f"consistency={ratio:.1%} < {self.consistency_ratio:.1%}"

    # =========================================================================
    # Mechanism 2: Global termination
    # =========================================================================

    def should_terminate_global(
        self,
        problems: List,
        iteration: int,
        T: int,
    ) -> Tuple[bool, str]:
        """
        Check if entire evolution should terminate.

        Terminates when the fraction of active (non-stopped) problems
        drops below global_active_ratio.

        Args:
            problems: List of all Problem instances
            iteration: Current iteration
            T: Total iterations

        Returns:
            (should_terminate, reason)
        """
        n_total = len(problems)
        n_stopped = sum(1 for p in problems if p.early_stop)
        n_active = n_total - n_stopped
        active_ratio = n_active / n_total if n_total > 0 else 0

        if active_ratio < self.global_active_ratio:
            return True, f"active_ratio={active_ratio:.1%} < {self.global_active_ratio:.1%}"

        return False, ""
