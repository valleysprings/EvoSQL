"""
Two-Level Early Stop Policy for Self-Evolve.

Mechanism 1 — Per-problem consistency:
    Check if the current round's candidates have consistent execution results.
    If the most common result_hash ratio >= consistency_ratio → early stop.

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
    consistency_ratio: float = 0.75   # Most common result_hash ratio threshold
    min_rounds: int = 2               # Minimum rounds before early stop kicks in

    # Global: active ratio
    global_active_ratio: float = 0.1  # < 10% active → terminate

    def __post_init__(self):
        """Print configuration summary on initialization."""
        from utils.logger import get_progress_logger
        logger = get_progress_logger()
        logger.info("EarlyStopPolicy Configuration:")
        logger.info(f"  Per-problem: consistency_ratio={self.consistency_ratio}, min_rounds={self.min_rounds}")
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
        Check if a problem should stop evolution based on result consistency.

        Looks at all candidates with a non-None result_hash (ignoring empty/error
        candidates). If the most common hash accounts for >= consistency_ratio
        of those candidates, the problem is considered converged.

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

        # Collect result_hashes from candidates that have one
        result_hashes = [
            c.exec_info.get('result_hash')
            for c in pool.candidates
            if c.exec_info and c.exec_info.get('result_hash') is not None
        ]

        if not result_hashes:
            return False, "no_result_hash"

        counter = Counter(result_hashes)
        most_common_hash, consistent_count = counter.most_common(1)[0]
        ratio = consistent_count / len(result_hashes)

        if ratio >= self.consistency_ratio:
            return True, f"consistency={ratio:.1%} (count={consistent_count}/{len(result_hashes)})"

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
