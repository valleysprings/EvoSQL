"""
ProblemState: Unified data structure for per-problem state in Self-Evolve.

This module provides a single, comprehensive data structure that combines:
1. Candidate pool management (deduplication, scoring, timestamp tracking)
2. Problem-level state (metadata, round history, checkpoint/resume)

Key Design Principles:
1. EARLIEST TIMESTAMP: When duplicate SQL is found, keep the earliest created_iter
   This ensures evaluation at time t only sees SQL first generated at t' <= t
2. DEDUPLICATION: By normalized SQL text AND equivalent execution results
3. COUNT TRACKING: Duplicate SQLs increment count for consistency analysis
4. CHECKPOINT/RESUME: to_dict/from_dict for serialization

Usage:
- Iteration-Evolve: Markovian aggregation, pool tracks all candidates
- Lineage-Evolve: Critic-based scoring, pool + target tracking
"""
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
import pickle
from pathlib import Path

from utils.eval.sql_execution import compare_results as _exec_compare_results
from memory.score import (
    compute_decayed_confidence,
    compute_decayed_verifier_scores,
    compute_consistency_bonuses,
    update_candidate_scores,
    mark_invalid_zero as _mark_invalid_zero,
)


@dataclass
class ProblemState:
    """
    Unified per-problem state with embedded candidate pool.

    Combines:
    - Candidate pool management (deduplication, scoring, timestamp tracking)
    - Problem-level state (metadata, round history, checkpoint/resume)

    Timestamp Semantics:
    - created_iter: The EARLIEST iteration when this SQL was first generated
    - Evaluation at iter t should only see SQL with created_iter <= t
    - Deduplication preserves earliest timestamp when merging duplicates

    Key Fields:
    - problem_meta: Original problem metadata (question, db_path, etc.)
    - candidates: Deduplicated list of candidates with metadata
    - all_candidates: Full chronological list (before dedup) for analysis
    - rounds: Per-iteration grouping for provenance tracking
    """

    problem_meta: Dict[str, Any] = field(default_factory=dict)
    candidates: List[Dict] = field(default_factory=list)
    _sql_index: Dict[str, int] = field(default_factory=dict)  # normalized_sql -> index
    all_candidates: List[Dict[str, Any]] = field(default_factory=list)
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    current_iter: int = field(default=0)
    extra: Dict[str, Any] = field(default_factory=dict)

    # Experience pool for auxiliary SQL results (Adaptive)
    experience: List[Dict[str, Any]] = field(default_factory=list)
    _experience_sql_index: Dict[str, int] = field(default_factory=dict)  # normalized_sql -> index

    # Early stop tracking
    early_stopped: bool = field(default=False)
    early_stop_iter: Optional[int] = field(default=None)  # Iteration when early stopped
    early_stop_reason: Optional[str] = field(default=None)  # Reason for early stop

    # =========================================================================
    # Private Helper Methods
    # =========================================================================

    @staticmethod
    def _normalize_sql(sql: str) -> str:
        """Normalize SQL for deduplication (strip whitespace, lowercase)."""
        if not sql:
            return ""
        return ' '.join(sql.lower().split())

    @staticmethod
    def _compare_results(result_a, result_b, order_matters: bool = True) -> bool:
        """
        Compare two execution results treating column order as irrelevant.

        Args:
            result_a: First SQL execution result (list of rows)
            result_b: Second SQL execution result
            order_matters: Whether row order matters (ORDER BY present)

        Returns:
            True if results are equivalent up to column permutation, else False.
        """
        if result_a is None or result_b is None:
            return False
        try:
            return _exec_compare_results(
                result_a,
                result_b,
                permute_columns=True,
                order_matters=order_matters,
            )
        except Exception:
            return False

    # =========================================================================
    # Factory Methods
    # =========================================================================

    @classmethod
    def from_problem(cls, problem: Dict[str, Any]) -> 'ProblemState':
        """Create ProblemState from a problem dict."""
        return cls(
            problem_meta={k: problem.get(k) for k in problem.keys()}
        )

    # =========================================================================
    # Candidate Deduplication and Merging
    # =========================================================================

    def _merge_duplicate(
        self,
        existing: Dict,
        candidate: Dict,
        exec_info: Dict,
        is_syntax_valid: bool,
        has_result: bool,
        norm_sql: str
    ):
        """
        Merge duplicate candidate metadata.

        CRITICAL: Always keep the EARLIEST created_iter (timestamp).
        This ensures evaluation at time t only sees SQL first generated at t' <= t.

        Updates:
        - count: increment for duplicate tracking
        - created_iter: keep minimum (earliest timestamp)
        - exec_info: prefer one with valid result
        - sources: track all sources for provenance
        """
        existing['count'] = existing.get('count', 1) + 1

        # CRITICAL: Keep earliest timestamp for proper eval filtering
        cand_iter = candidate.get('created_iter')
        if cand_iter is not None:
            existing_iter = existing.get('created_iter')
            if existing_iter is None or cand_iter < existing_iter:
                existing['created_iter'] = cand_iter

        # Prefer exec_info that has a result
        if has_result and not existing.get('valid', False):
            existing['exec_info'] = exec_info
            existing['valid'] = True
            existing['syntax_only_valid'] = is_syntax_valid
        elif is_syntax_valid and not existing.get('syntax_only_valid', False):
            existing['syntax_only_valid'] = True
            if 'exec_info' not in existing:
                existing['exec_info'] = exec_info

        # Track sources
        sources = existing.get('sources', [existing.get('source', 'unknown')])
        new_source = candidate.get('source', 'unknown')
        if new_source not in sources:
            sources.append(new_source)
        existing['sources'] = sources

        # Index this SQL text
        if norm_sql:
            self._sql_index[norm_sql] = self._sql_index.get(norm_sql, self.candidates.index(existing))

        return existing['valid']

    def add(self, candidate: Dict) -> bool:
        """
        Add a candidate to pool with deduplication.

        If SQL already exists:
        - Increment count
        - Keep exec_info with result (prefer has_result=True)
        - Keep earliest created_iter timestamp
        - Scores will be averaged when updated

        Returns True if valid (has result), False otherwise.
        Returns False and skips if no SQL (parse error during generation).
        """
        sql = candidate.get('sql', '')
        if not sql or not sql.strip():
            # No SQL generated (parse error) - don't add to pool
            return False

        exec_info = candidate.get('exec_info', {})
        is_syntax_valid = exec_info.get('syntax_valid', False)
        has_result = exec_info.get('has_result', False)

        candidate['syntax_only_valid'] = is_syntax_valid
        candidate['valid'] = is_syntax_valid and has_result

        norm_sql = self._normalize_sql(sql)

        # Check for duplicate by normalized SQL only
        # NOTE: Do NOT deduplicate by execution result - different SQL with same result should be kept separate
        if norm_sql and norm_sql in self._sql_index:
            idx = self._sql_index[norm_sql]
            existing = self.candidates[idx]
            return self._merge_duplicate(existing, candidate, exec_info, is_syntax_valid, has_result, norm_sql)

        # New SQL - add to pool
        candidate['count'] = 1
        candidate['sources'] = [candidate.get('source', 'unknown')]
        self.candidates.append(candidate)
        if norm_sql:
            self._sql_index[norm_sql] = len(self.candidates) - 1
        return candidate['valid']

    def add_many(self, candidates: List[Dict]) -> int:
        """Add multiple candidates. Returns count of valid ones."""
        return sum(1 for cand in candidates if self.add(cand))

    def add_candidates(
        self,
        iteration: int,
        candidates: List[Dict[str, Any]],
        add_to_pool: bool = True,
        source: str = None
    ):
        """
        Add candidates from a specific iteration with round tracking.

        Args:
            iteration: Current iteration number (becomes created_iter)
            candidates: List of candidate dicts
            add_to_pool: Whether to add to pool (with dedup)
            source: Optional source label (elicit/mutation/overgen)
        """
        if not candidates:
            return

        round_candidates = []
        for cand in candidates:
            if 'created_iter' not in cand:
                cand['created_iter'] = iteration
            if source and 'source' not in cand:
                cand['source'] = source

            round_candidates.append(cand)
            self.all_candidates.append(cand)

            if add_to_pool:
                self.add(cand)

        self.rounds.append({
            'iteration': iteration,
            'source': source or 'unknown',
            'n_candidates': len(round_candidates),
            'candidates': round_candidates,
        })
        self.current_iter = max(self.current_iter, iteration)

    # =========================================================================
    # Pool Statistics
    # =========================================================================

    @property
    def valid_size(self) -> int:
        """Number of valid candidates."""
        return sum(1 for c in self.candidates if c.get('valid', False))

    @property
    def size(self) -> int:
        """Total number of unique candidates in pool."""
        return len(self.candidates)

    @property
    def syntax_valid_size(self) -> int:
        """Number of syntax-valid candidates."""
        return sum(1 for c in self.candidates if c.get('syntax_only_valid', False))

    # =========================================================================
    # Candidate Retrieval
    # =========================================================================

    def get_valid(self) -> List[Dict]:
        """Get all valid candidates."""
        return [c for c in self.candidates if c.get('valid', False)]

    def get_invalid(self) -> List[Dict]:
        """Get all invalid candidates."""
        return [c for c in self.candidates if not c.get('valid', False)]

    def get_unscored_valid(self) -> List[Dict]:
        """Get valid candidates that haven't been scored yet."""
        return [c for c in self.get_valid() if 'confidence' not in c]

    def get_syntax_valid(self) -> List[Dict]:
        """Get all syntax-valid candidates."""
        return [c for c in self.candidates if c.get('syntax_only_valid', False)]

    def get_all_unscored(self) -> List[Dict]:
        """Get ALL candidates that haven't been scored yet."""
        return [c for c in self.candidates if 'confidence' not in c]

    # =========================================================================
    # Experience Pool (Auxiliary SQL Results)
    # =========================================================================

    def add_experience(
        self,
        exp: Dict[str, Any],
        iteration: int = None,
        deduplicate: bool = False,
    ) -> bool:
        """
        Add auxiliary SQL result to experience pool.

        Args:
            exp: Dict with keys: purpose, description, sql, result, error
            iteration: Iteration when this experience was generated
            deduplicate: If True, skip duplicate SQLs (keep earliest)

        Returns:
            True if added (new), False if duplicate and skipped
        """
        if iteration is not None:
            exp['created_iter'] = iteration

        if deduplicate:
            sql = exp.get('sql', '')
            if sql:
                norm_sql = self._normalize_sql(sql)
                if norm_sql in self._experience_sql_index:
                    # Duplicate - update count and keep earliest timestamp
                    idx = self._experience_sql_index[norm_sql]
                    existing = self.experience[idx]
                    existing['count'] = existing.get('count', 1) + 1
                    # Keep earliest created_iter
                    if iteration is not None:
                        existing_iter = existing.get('created_iter')
                        if existing_iter is None or iteration < existing_iter:
                            existing['created_iter'] = iteration
                    return False

                # New experience - add to index
                self._experience_sql_index[norm_sql] = len(self.experience)

        exp['count'] = exp.get('count', 1)
        self.experience.append(exp)
        return True

    def add_experiences(
        self,
        exps: List[Dict[str, Any]],
        iteration: int = None,
        deduplicate: bool = False,
    ) -> int:
        """Add multiple experiences. Returns count of new (non-duplicate) entries."""
        return sum(1 for exp in exps if self.add_experience(exp, iteration, deduplicate))

    def get_experience(self, iteration: int = None) -> List[Dict]:
        """
        Get experience up to given iteration.

        Args:
            iteration: Max iteration (None = all)

        Returns:
            List of experience dicts
        """
        if iteration is None:
            return list(self.experience)
        return [e for e in self.experience if e.get('created_iter', 0) <= iteration]

    def get_distributed_experience(self, iteration: int = None, top_k: int = 10) -> List[Dict]:
        """
        Get accumulated experience for distribution, with top-k selection if needed.

        Prioritizes scored experience, falls back to unscored.

        Args:
            iteration: Max iteration (None = all)
            top_k: Maximum number of experience entries to return

        Returns:
            List of experience dicts, sorted by score (descending)
        """
        all_exp = self.get_experience(iteration)

        if len(all_exp) <= top_k:
            return all_exp

        # Separate scored and unscored
        scored = [e for e in all_exp if 'score' in e]
        unscored = [e for e in all_exp if 'score' not in e]

        # Sort scored by score descending
        scored.sort(key=lambda x: x.get('score', 0), reverse=True)

        # Take top-k, prioritizing scored
        result = scored[:top_k]
        remaining = top_k - len(result)
        if remaining > 0 and unscored:
            result.extend(unscored[:remaining])

        return result

    # =========================================================================
    # Timestamp-Based Filtering (for Eval)
    # =========================================================================

    def get_by_iter_leq(self, t: int, valid_only: bool = False) -> List[Dict]:
        """
        Return candidates whose created_iter <= t.

        CRITICAL: This ensures evaluation at time t doesn't see future-generated SQL.
        """
        if t is None:
            return self.get_valid() if valid_only else list(self.candidates)
        filtered = []
        for c in self.candidates:
            ci = c.get('created_iter')
            if ci is None or ci <= t:
                if valid_only and not c.get('valid', False):
                    continue
                filtered.append(c)
        return filtered

    def snapshot_candidates(self, t: Optional[int] = None, valid_only: bool = False) -> List[Dict[str, Any]]:
        """Get candidates snapshot at time t."""
        return self.get_by_iter_leq(t, valid_only=valid_only)

    # =========================================================================
    # Top-K Selection
    # =========================================================================

    def get_top_k(
        self,
        k: int,
        t: Optional[int] = None,
        valid_only: bool = True,
        gamma: float = 0.9,
        consistency_weight: float = 0.5,
    ) -> List[Dict]:
        """
        Get top-K candidates from entire lineage with on-the-fly confidence computation.

        Args:
            k: Number of candidates to return
            t: Optional timestamp cutoff (None = use current_iter)
            valid_only: Only consider valid candidates
            gamma: Decay factor for confidence computation
            consistency_weight: Weight for consistency bonus

        Returns:
            Top-K candidates sorted by confidence
        """
        if t is None:
            t = self.current_iter
        from collections import Counter

        base = self.get_by_iter_leq(t, valid_only=valid_only)

        # Compute consistency bonus based on candidates at time t
        # bonus = weight * max_score * consistency_ratio
        # Max bonus = 0.5 * 10 = 5 when all candidates have same result
        max_score = 10.0
        n_valid = len(base)
        if n_valid > 0:
            hash_counts = Counter(
                c.get('exec_info', {}).get('result_hash')
                for c in base
                if c.get('exec_info', {}).get('result_hash') is not None
            )
            consistency_bonuses = {
                h: consistency_weight * max_score * (count / n_valid)
                for h, count in hash_counts.items()
            }
        else:
            consistency_bonuses = {}

        # Compute confidence on-the-fly for each candidate at timestamp t
        from memory.score import compute_decayed_confidence

        candidates_with_conf = []
        for cand in base:
            # Filter score_history to only include scores at timestamp <= t
            score_history = cand.get('score_history', [])
            valid_scores = [(conf, ts) for conf, ts in score_history if ts <= t]

            # Get consistency bonus
            result_hash = cand.get('exec_info', {}).get('result_hash')
            bonus = consistency_bonuses.get(result_hash, 0.0) if result_hash else 0.0

            if valid_scores:
                # Aggregate scores with gamma decay + consistency bonus
                conf_at_t = compute_decayed_confidence(
                    valid_scores, t, gamma, consistency_bonus=bonus
                )
            else:
                # No scores at timestamp <= t means not yet scored at this time
                conf_at_t = 0.0  # No score, no bonus

            candidates_with_conf.append((cand, conf_at_t))

        # Sort by computed confidence
        candidates_with_conf.sort(key=lambda x: (x[1], x[0].get('count', 1)), reverse=True)

        return [cand for cand, _ in candidates_with_conf[:k]]


    # =========================================================================
    # Score Management (delegates to candidate_score module)
    # =========================================================================

    def update_scores(
        self,
        scored_candidates: List[Dict],
        gamma: float = 0.9,
        consistency_weight: float = 0.5,
    ):
        """Update confidence scores. Delegates to candidate_score module."""
        update_candidate_scores(
            self.candidates, scored_candidates, self.current_iter,
            self._normalize_sql, gamma, consistency_weight
        )

    def mark_invalid_zero(self):
        """Mark all invalid candidates with confidence=0."""
        _mark_invalid_zero(self.candidates)

    def mark_early_stop(self, iteration: int, reason: str = None):
        """Mark this problem as early stopped at given iteration."""
        self.early_stopped = True
        self.early_stop_iter = iteration
        self.early_stop_reason = reason

    # =========================================================================
    # Serialization
    # =========================================================================

    def to_json(self) -> Dict[str, Any]:
        """Export state as JSON-serializable dict (for analysis/debugging)."""
        return {
            'problem_meta': self.problem_meta,
            'candidates': self.candidates,
            'all_candidates': self.all_candidates,
            'rounds': self.rounds,
            'current_iter': self.current_iter,
            'extra': self.extra,
            'experience': self.experience,
            'early_stopped': self.early_stopped,
            'early_stop_iter': self.early_stop_iter,
            'early_stop_reason': self.early_stop_reason,
        }

    # =========================================================================
    # File-based Checkpoint/Resume (pickle for speed)
    # =========================================================================

    def save_checkpoint(self, checkpoint_dir: str, iteration: int = None) -> str:
        """Save state to checkpoint file (pickle + json)."""
        import json
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        iter_num = iteration if iteration is not None else self.current_iter

        # Save pickle (for fast loading)
        pkl_file = checkpoint_path / f"problem_state_iter_{iter_num}.pkl"
        with open(pkl_file, 'wb') as f:
            pickle.dump(self, f)

        # Save JSON (for human reading)
        json_file = checkpoint_path / f"problem_state_iter_{iter_num}.json"
        with open(json_file, 'w') as f:
            json.dump(self.to_json(), f, indent=2, ensure_ascii=False)

        return str(pkl_file)

    @classmethod
    def load_checkpoint(cls, checkpoint_file: str) -> 'ProblemState':
        """Load state from checkpoint file (pickle)."""
        with open(checkpoint_file, 'rb') as f:
            return pickle.load(f)

    # =========================================================================
    # Statistics and Summary
    # =========================================================================

    def summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        return {
            'total_candidates': len(self.all_candidates),
            'unique_in_pool': self.size,
            'valid_in_pool': self.valid_size,
            'syntax_valid': self.syntax_valid_size,
            'n_experience': len(self.experience),
            'n_rounds': len(self.rounds),
            'current_iter': self.current_iter,
            'early_stopped': self.early_stopped,
            'early_stop_iter': self.early_stop_iter,
            'early_stop_reason': self.early_stop_reason,
        }

    def __repr__(self) -> str:
        stats = self.summary()
        return (
            f"ProblemState(total={stats['total_candidates']}, "
            f"pool={stats['unique_in_pool']}, "
            f"valid={stats['valid_in_pool']}, "
            f"rounds={stats['n_rounds']})"
        )
