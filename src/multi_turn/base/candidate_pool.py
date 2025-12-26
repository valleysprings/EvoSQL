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
        """
        exec_info = candidate.get('exec_info', {})
        is_syntax_valid = exec_info.get('syntax_valid', False)
        has_result = exec_info.get('has_result', False)

        candidate['syntax_only_valid'] = is_syntax_valid
        candidate['valid'] = is_syntax_valid and has_result

        sql = candidate.get('sql', '')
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

    def get_top_k(self, k: int) -> List[Dict]:
        """Get top-K candidates (valid first, then invalid, both by confidence)."""
        valid = sorted(self.get_valid(), key=lambda x: x.get('confidence', 0), reverse=True)
        invalid = sorted(self.get_invalid(), key=lambda x: x.get('confidence', 0), reverse=True)
        result = valid[:k]
        if len(result) < k:
            result.extend(invalid[:k - len(result)])
        return result

    def get_top_k_valid(self, k: int) -> List[Dict]:
        """Get top-K valid candidates sorted by confidence."""
        valid = self.get_valid()
        if not valid:
            return []
        sorted_valid = sorted(
            valid,
            key=lambda x: (x.get('confidence', 0), x.get('count', 1)),
            reverse=True,
        )
        return sorted_valid[:k]

    def get_top_k_by_iter(self, t: int, k: int, valid_only: bool = True, gamma: float = 0.9) -> List[Dict]:
        """
        Top-K filtered by created_iter cutoff with on-the-fly confidence computation.

        IMPORTANT: Confidence is computed on-the-fly for timestamp t because
        gamma decay means confidence varies at different timestamps.

        Args:
            t: Timestamp cutoff (only candidates with created_iter <= t)
            k: Number of candidates to return
            valid_only: Only consider valid candidates
            gamma: Decay factor for confidence computation

        Returns:
            Top-K candidates sorted by confidence computed at time t
        """
        base = self.get_by_iter_leq(t, valid_only=valid_only)

        # Compute confidence on-the-fly for each candidate at timestamp t
        candidates_with_conf = []
        for cand in base:
            # Filter score_history to only include scores at timestamp <= t
            score_history = cand.get('score_history', [])
            valid_scores = [(conf, ts) for conf, ts in score_history if ts <= t]

            if valid_scores:
                # Aggregate scores with gamma decay, then average
                # conf_at_t = mean(conf_i * gamma^(t - ts_i)) for all scores at ts_i <= t
                conf_at_t = self._compute_decayed_confidence(valid_scores, t, gamma)
            else:
                # No scores at timestamp <= t means not yet scored at this time
                conf_at_t = 0.0

            candidates_with_conf.append((cand, conf_at_t))

        # Sort by computed confidence
        candidates_with_conf.sort(key=lambda x: (x[1], x[0].get('count', 1)), reverse=True)

        return [cand for cand, _ in candidates_with_conf[:k]]

    def top_k_at(self, t: Optional[int], k: int, valid_only: bool = True, gamma: float = 0.9) -> List[Dict[str, Any]]:
        """Get top-K candidates at time t."""
        return self.get_top_k_by_iter(t, k, valid_only=valid_only, gamma=gamma)

    def get_best_base(self) -> Optional[Dict]:
        """Get the candidate with highest confidence as base for over-gen."""
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda x: x.get('confidence', 0))

    # =========================================================================
    # Score Management
    # =========================================================================

    def _compute_decayed_confidence(
        self,
        score_history: List[tuple],
        current_iter: int,
        gamma: float = 0.9
    ) -> float:
        """
        Compute confidence with temporal decay (like RL gamma discount).

        Earlier scores are decayed more heavily. Formula:
        - For each (score, timestamp): decayed = score * gamma^(current_iter - timestamp)
        - Final confidence = mean(all decayed scores)

        Args:
            score_history: List of (confidence, timestamp) tuples
            current_iter: Current iteration for decay calculation
            gamma: Decay factor (0 < gamma <= 1), default 0.9

        Returns:
            Decayed average confidence score
        """
        if not score_history:
            return 0.0

        decayed_scores = []
        for conf, timestamp in score_history:
            # Decay scores: score * gamma^(time_diff)
            # Current round scores are not decayed (time_diff = 0)
            time_diff = current_iter - timestamp
            decayed = conf * (gamma ** time_diff)
            decayed_scores.append(decayed)

        return sum(decayed_scores) / len(decayed_scores)

    def _compute_decayed_verifier_scores(
        self,
        verifier_history: List[tuple],
        current_iter: int,
        gamma: float = 0.9
    ) -> Dict[str, float]:
        """
        Compute decayed verifier scores for all dimensions.

        Args:
            verifier_history: List of (verifier_scores_dict, timestamp) tuples
            current_iter: Current iteration for decay calculation
            gamma: Decay factor

        Returns:
            Dict with decayed average for each dimension
        """
        if not verifier_history:
            return {'syntax': 0, 'schema': 0, 'logic': 0, 'completeness': 0, 'confidence': 0}

        keys = ['syntax', 'schema', 'logic', 'completeness']
        result = {k: 0.0 for k in keys}

        for scores, timestamp in verifier_history:
            time_diff = current_iter - timestamp
            decay = gamma ** time_diff
            for k in keys:
                result[k] += scores.get(k, 0) * decay

        n = len(verifier_history)
        for k in keys:
            result[k] /= n

        # confidence is computed separately
        return result

    def update_scores(self, scored_candidates: List[Dict], gamma: float = 0.9):
        """
        Update confidence scores with temporal decay (gamma discount).

        Scores are stored as (confidence, timestamp) pairs. Final confidence
        is computed as the decayed average, where earlier scores are weighted
        less (similar to RL gamma discount).

        Args:
            scored_candidates: List of candidates with new scores
            gamma: Decay factor for temporal discount (default 0.9)
        """
        score_map = {}
        for c in scored_candidates:
            norm_sql = self._normalize_sql(c.get('sql', ''))
            if norm_sql:
                score_map[norm_sql] = c

        for cand in self.candidates:
            norm_sql = self._normalize_sql(cand.get('sql', ''))
            if norm_sql and norm_sql in score_map:
                scored = score_map[norm_sql]
                new_conf = scored.get('confidence', 0)
                new_scores = scored.get('verifier_scores', {})
                timestamp = self.current_iter

                # Initialize score_history if not exists
                if 'score_history' not in cand:
                    cand['score_history'] = []
                if 'verifier_history' not in cand:
                    cand['verifier_history'] = []

                # Append new score with timestamp
                cand['score_history'].append((new_conf, timestamp))
                cand['verifier_history'].append((new_scores.copy(), timestamp))

                # Update score_count for backward compatibility
                cand['score_count'] = len(cand['score_history'])

                # Compute decayed confidence
                cand['confidence'] = self._compute_decayed_confidence(
                    cand['score_history'],
                    self.current_iter,
                    gamma
                )

                # Compute decayed verifier scores
                decayed_verifier = self._compute_decayed_verifier_scores(
                    cand['verifier_history'],
                    self.current_iter,
                    gamma
                )
                decayed_verifier['confidence'] = cand['confidence']
                cand['verifier_scores'] = decayed_verifier

                # Targets
                existing_targets = cand.get('targets', [])
                new_target = scored.get('next_target')
                if new_target and new_target not in existing_targets:
                    existing_targets.append(new_target)
                cand['targets'] = existing_targets
                cand['next_target'] = new_target

                # Text fields
                for field in ['issues', 'reasoning']:
                    if scored.get(field):
                        old_val = cand.get(field, '')
                        new_val = scored[field]
                        if old_val and new_val not in old_val:
                            cand[field] = f"{old_val} | {new_val}"
                        else:
                            cand[field] = new_val

                if 'verifier_raw_response' in scored:
                    cand['verifier_raw_response'] = scored['verifier_raw_response']

    def recompute_all_confidences(self, gamma: float = 0.9):
        """
        Recompute all candidate confidences with current iteration and gamma.

        Call this after current_iter changes to update decay weights.
        """
        for cand in self.candidates:
            if 'score_history' in cand and cand['score_history']:
                cand['confidence'] = self._compute_decayed_confidence(
                    cand['score_history'],
                    self.current_iter,
                    gamma
                )
                if 'verifier_history' in cand:
                    decayed_verifier = self._compute_decayed_verifier_scores(
                        cand['verifier_history'],
                        self.current_iter,
                        gamma
                    )
                    decayed_verifier['confidence'] = cand['confidence']
                    cand['verifier_scores'] = decayed_verifier

    def mark_invalid_zero(self):
        """Mark all invalid candidates with confidence=0."""
        for cand in self.get_invalid():
            if 'confidence' not in cand:
                cand['confidence'] = 0
                cand['verifier_scores'] = {
                    'syntax': 0, 'schema': 0, 'logic': 0,
                    'completeness': 0, 'confidence': 0
                }

    # =========================================================================
    # Serialization for Checkpoint/Resume
    # =========================================================================

    def to_dict(self) -> Dict[str, Any]:
        """Serialize state for checkpointing."""
        return {
            'problem_meta': self.problem_meta,
            'candidates': self.candidates,
            '_sql_index': self._sql_index,
            'all_candidates': self.all_candidates,
            'rounds': self.rounds,
            'current_iter': self.current_iter,
            'extra': self.extra,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ProblemState':
        """Restore state from checkpoint dict."""
        state = cls()
        state.problem_meta = data.get('problem_meta', {})
        state.candidates = data.get('candidates', [])
        state._sql_index = data.get('_sql_index', {})
        state.all_candidates = data.get('all_candidates', [])
        state.rounds = data.get('rounds', [])
        state.current_iter = data.get('current_iter', 0)
        state.extra = data.get('extra', {})
        return state

    # =========================================================================
    # File-based Checkpoint/Resume
    # =========================================================================

    def save_checkpoint(self, checkpoint_dir: str, iteration: int = None) -> str:
        """Save state to checkpoint file."""
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        iter_num = iteration if iteration is not None else self.current_iter
        filename = checkpoint_path / f"problem_state_iter_{iter_num}.pkl"

        with open(filename, 'wb') as f:
            pickle.dump(self.to_dict(), f)

        return str(filename)

    @classmethod
    def load_checkpoint(cls, checkpoint_file: str) -> 'ProblemState':
        """Load state from checkpoint file."""
        with open(checkpoint_file, 'rb') as f:
            data = pickle.load(f)
        return cls.from_dict(data)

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
            'n_rounds': len(self.rounds),
            'current_iter': self.current_iter,
        }

    def __repr__(self) -> str:
        stats = self.summary()
        return (
            f"ProblemState(total={stats['total_candidates']}, "
            f"pool={stats['unique_in_pool']}, "
            f"valid={stats['valid_in_pool']}, "
            f"rounds={stats['n_rounds']})"
        )
