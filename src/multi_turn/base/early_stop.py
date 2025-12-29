"""
Three-Level Early Stop Policy for Self-Evolve.

Provides a unified abstraction for stopping evolution at different granularities:

Level 1 (Candidate): Stop mutating a specific candidate
    - Verifier returns NONE (model thinks SQL is correct)
    - Candidate confidence >= threshold

Level 2 (Problem): Stop evolving a specific problem
    - High-confidence + consistent results
    - No improvement over N rounds
    - All candidates stopped (no mutation targets)

Level 3 (Global): Terminate entire evolution
    - Active problems ratio below threshold
    - Global iteration limit reached
    - Global improvement plateau

Usage:
    policy = EarlyStopPolicy(
        # Level 1: Candidate
        candidate_conf_threshold=9,

        # Level 2: Problem
        problem_conf_threshold=8,
        problem_consistency_ratio=0.5,
        problem_no_improve_rounds=2,

        # Level 3: Global
        global_active_ratio=0.1,
    )

    # Check each level
    if policy.should_stop_candidate(candidate):
        candidate['mutation_stopped'] = True

    should_stop, reason = policy.should_stop_problem(pool, K)
    if should_stop:
        problem['early_stop'] = True

    if policy.should_terminate_global(problems, iteration):
        break  # Stop evolution
"""

from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class EarlyStopPolicy:
    """
    Unified early stop policy with three levels.

    Each level can be independently configured and disabled.
    """

    # =========================================================================
    # Level 1: Candidate-level stopping
    # =========================================================================
    candidate_conf_threshold: float = 10.0  # Stop if confidence >= this
    candidate_stop_on_none: bool = True     # Stop if verifier returns NONE

    # =========================================================================
    # Level 2: Problem-level stopping
    # =========================================================================
    problem_enabled: bool = True
    problem_conf_threshold: float = 8.0     # High confidence threshold (relaxed from 10)
    problem_consistency_ratio: float = 0.5  # Ratio of consistent results needed (relaxed from 0.75)
    problem_min_valid_ratio: float = 0.5    # Min ratio of valid candidates (K/2)
    problem_no_improve_rounds: int = 0      # Stop if no improvement for N rounds (0 = disabled)

    # =========================================================================
    # Level 3: Global-level termination
    # =========================================================================
    global_active_ratio: float = 0.1        # Terminate if active < this ratio
    global_no_improve_rounds: int = 0       # Terminate if global greedy no improve (0 = disabled)

    # =========================================================================
    # Internal state tracking
    # =========================================================================
    _problem_history: Dict[int, List[float]] = field(default_factory=dict)  # prob_idx -> greedy history
    _global_history: List[float] = field(default_factory=list)  # global greedy history

    # =========================================================================
    # Level 1: Candidate-level checks
    # =========================================================================

    def should_stop_candidate(self, candidate: Dict) -> Tuple[bool, str]:
        """
        Check if a candidate should stop being mutated.

        A stopped candidate won't be selected as mutation base, but remains
        in the pool for final selection.

        Args:
            candidate: Candidate dict with confidence, next_target, etc.

        Returns:
            (should_stop, reason)
        """
        # Check 1: NONE target (verifier thinks it's correct)
        if self.candidate_stop_on_none:
            next_target = candidate.get('next_target')
            if next_target == 'NONE':
                return True, "verifier_none"

        # Check 2: High confidence
        conf = candidate.get('confidence', 0)
        if conf >= self.candidate_conf_threshold:
            return True, f"high_conf_{conf}"

        return False, ""

    def mark_stopped_candidates(self, candidates: List[Dict]) -> int:
        """
        Mark candidates that should stop mutation.

        Args:
            candidates: List of candidates to check

        Returns:
            Number of candidates marked as stopped
        """
        count = 0
        for cand in candidates:
            if cand.get('mutation_stopped', False):
                continue  # Already stopped

            should_stop, reason = self.should_stop_candidate(cand)
            if should_stop:
                cand['mutation_stopped'] = True
                cand['stop_reason'] = reason
                count += 1

        return count

    # =========================================================================
    # Level 2: Problem-level checks
    # =========================================================================

    def should_stop_problem(
        self,
        pool,  # ProblemState
        K: int,
        prob_idx: int = -1,
    ) -> Tuple[bool, str]:
        """
        Check if a problem should stop evolution.

        More relaxed than the original strict conditions:
        - High confidence threshold: 10 -> 8
        - Consistency ratio: 75% -> 50%
        - Added: no improvement detection

        Args:
            pool: ProblemState with candidates
            K: Target number of candidates
            prob_idx: Problem index for history tracking

        Returns:
            (should_stop, reason)
        """
        if not self.problem_enabled:
            return False, "disabled"

        valid_cands = pool.get_valid()

        # Condition 1: Need enough valid candidates
        min_valid = int(K * self.problem_min_valid_ratio)
        if len(valid_cands) < min_valid:
            return False, f"valid={len(valid_cands)} < min={min_valid}"

        # Condition 2: High confidence candidates
        high_conf_cands = [
            c for c in valid_cands
            if c.get('confidence', 0) >= self.problem_conf_threshold
            and c.get('exec_info', {}).get('has_result', False)
        ]

        min_high_conf = int(K * self.problem_consistency_ratio)
        if len(high_conf_cands) < min_high_conf:
            return False, f"high_conf={len(high_conf_cands)} < min={min_high_conf}"

        # Condition 3: Result consistency among high-confidence candidates
        result_hashes = [
            c.get('exec_info', {}).get('result_hash')
            for c in high_conf_cands
            if c.get('exec_info', {}).get('result_hash') is not None
        ]

        if not result_hashes:
            return False, "no_result_hash"

        counter = Counter(result_hashes)
        most_common_hash, consistent_count = counter.most_common(1)[0]

        min_consistent = int(K * self.problem_consistency_ratio)
        if consistent_count < min_consistent:
            return False, f"consistent={consistent_count} < min={min_consistent}"

        # All conditions met
        return True, f"conf>={self.problem_conf_threshold}:{len(high_conf_cands)}, consistent:{consistent_count}"

    def check_problem_no_improvement(
        self,
        prob_idx: int,
        current_greedy: float,
    ) -> Tuple[bool, str]:
        """
        Check if problem has no improvement for N rounds.

        Args:
            prob_idx: Problem index
            current_greedy: Current round's greedy accuracy

        Returns:
            (should_stop, reason)
        """
        if self.problem_no_improve_rounds <= 0:
            return False, "disabled"

        # Initialize history
        if prob_idx not in self._problem_history:
            self._problem_history[prob_idx] = []

        history = self._problem_history[prob_idx]
        history.append(current_greedy)

        # Check if no improvement for N rounds
        if len(history) > self.problem_no_improve_rounds:
            recent = history[-self.problem_no_improve_rounds:]
            if all(recent[i] >= recent[i+1] for i in range(len(recent)-1)):
                # Non-increasing for N rounds
                return True, f"no_improve_{self.problem_no_improve_rounds}_rounds"

        return False, ""

    # =========================================================================
    # Level 3: Global-level checks
    # =========================================================================

    def should_terminate_global(
        self,
        problems: List[Dict],
        iteration: int,
        T: int,
    ) -> Tuple[bool, str]:
        """
        Check if entire evolution should terminate.

        Args:
            problems: List of all problem dicts
            iteration: Current iteration
            T: Total iterations

        Returns:
            (should_terminate, reason)
        """
        # Check 1: Active ratio
        n_total = len(problems)
        n_stopped = sum(1 for p in problems if p.get('early_stop', False))
        n_active = n_total - n_stopped
        active_ratio = n_active / n_total if n_total > 0 else 0

        if active_ratio < self.global_active_ratio:
            return True, f"active_ratio={active_ratio:.1%} < {self.global_active_ratio:.1%}"

        return False, ""

    def check_global_no_improvement(
        self,
        current_greedy: float,
    ) -> Tuple[bool, str]:
        """
        Check if global greedy accuracy has no improvement.

        Args:
            current_greedy: Current round's global greedy accuracy

        Returns:
            (should_terminate, reason)
        """
        if self.global_no_improve_rounds <= 0:
            return False, "disabled"

        self._global_history.append(current_greedy)

        if len(self._global_history) > self.global_no_improve_rounds:
            recent = self._global_history[-self.global_no_improve_rounds:]
            if all(recent[i] >= recent[i+1] for i in range(len(recent)-1)):
                return True, f"global_no_improve_{self.global_no_improve_rounds}_rounds"

        return False, ""

    # =========================================================================
    # Summary and logging
    # =========================================================================

    def get_config_summary(self) -> str:
        """Get configuration summary for logging."""
        lines = [
            "EarlyStopPolicy Configuration:",
            f"  Level 1 (Candidate):",
            f"    - Stop on NONE: {self.candidate_stop_on_none}",
            f"    - Confidence threshold: {self.candidate_conf_threshold}",
            f"  Level 2 (Problem):",
            f"    - Enabled: {self.problem_enabled}",
            f"    - Confidence threshold: {self.problem_conf_threshold}",
            f"    - Consistency ratio: {self.problem_consistency_ratio}",
            f"    - Min valid ratio: {self.problem_min_valid_ratio}",
            f"    - No-improve rounds: {self.problem_no_improve_rounds}",
            f"  Level 3 (Global):",
            f"    - Active ratio threshold: {self.global_active_ratio}",
            f"    - No-improve rounds: {self.global_no_improve_rounds}",
        ]
        return "\n".join(lines)

    def reset_history(self):
        """Reset all history tracking (for new run)."""
        self._problem_history.clear()
        self._global_history.clear()

    # =========================================================================
    # Finalize: Select top-K and final candidates
    # =========================================================================

    def finalize_problems(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        iteration: int,
        gamma: float = 0.9,
        consistency_weight: float = 0.5,
        seed: int = 42,
    ):
        """
        Finalize all problems: select top-K and final candidates.

        Called at:
        - Last iteration (T-1)
        - Global early termination
        - Problem-level early stop

        Args:
            problems: List of problem dicts
            K: Number of top candidates to select
            M: Number of final candidates for output
            iteration: Current iteration
            gamma: Decay factor for confidence
            consistency_weight: Weight for consistency bonus
            seed: Random seed for softmax selection
        """
        from multi_turn.base.candidate_selection import group_candidates_for_mutation

        for problem in problems:
            pool = problem.get('pool')
            if pool is None:
                continue

            # Mark invalid candidates
            pool.mark_invalid_zero()

            # Get top-K from entire lineage
            top_k = pool.get_top_k(
                K, t=iteration,
                valid_only=True,
                gamma=gamma,
                consistency_weight=consistency_weight
            )
            problem['top_k_candidates'] = top_k
            problem['n_valid'] = pool.valid_size

            # Select M candidates using softmax (no decay for final selection)
            groups = group_candidates_for_mutation(
                top_k, num_groups=1, M=M, seed=seed, use_decay=False
            )
            problem['selected_candidates'] = groups[0] if groups else []


# ============================================================================
# Consistency computation utilities
# ============================================================================

def compute_consistency_score(
    candidate: Dict,
    all_candidates: List[Dict],
    weight: float = 0.5,
) -> float:
    """
    Compute consistency bonus for a candidate based on result agreement.

    Consistency = (count of candidates with same result_hash) / (total valid candidates)

    This helps identify candidates that are likely correct because multiple
    independent generations arrived at the same answer.

    Args:
        candidate: The candidate to score
        all_candidates: All candidates in the pool
        weight: Weight for consistency bonus (default 0.5)

    Returns:
        Consistency bonus score (0 to weight)
    """
    cand_hash = candidate.get('exec_info', {}).get('result_hash')
    if cand_hash is None:
        return 0.0

    # Count candidates with same result
    valid_candidates = [c for c in all_candidates if c.get('valid', False)]
    if not valid_candidates:
        return 0.0

    same_result_count = sum(
        1 for c in valid_candidates
        if c.get('exec_info', {}).get('result_hash') == cand_hash
    )

    consistency_ratio = same_result_count / len(valid_candidates)
    return weight * consistency_ratio


def compute_all_consistency_scores(
    candidates: List[Dict],
    weight: float = 0.5,
    max_score: float = 10.0,
) -> Dict[str, float]:
    """
    Compute consistency scores for all candidates efficiently.

    Formula:
        consistency_ratio = count(same_result) / count(all_valid)
        bonus = weight * max_score * consistency_ratio

    Example (weight=0.5, max_score=10):
        - If 100% of candidates have same result: bonus = 5
        - If 60% of candidates have same result: bonus = 3

    Args:
        candidates: List of all candidates
        weight: Weight for consistency bonus (default 0.5)
        max_score: Maximum confidence score (default 10)

    Returns:
        Dict mapping result_hash -> consistency_bonus
    """
    # Count occurrences of each result_hash
    valid_candidates = [c for c in candidates if c.get('valid', False)]
    n_valid = len(valid_candidates)

    if n_valid == 0:
        return {}

    hash_counts = Counter(
        c.get('exec_info', {}).get('result_hash')
        for c in valid_candidates
        if c.get('exec_info', {}).get('result_hash') is not None
    )

    # Compute bonus: weight * max_score * consistency_ratio
    return {
        h: weight * max_score * (count / n_valid)
        for h, count in hash_counts.items()
    }
