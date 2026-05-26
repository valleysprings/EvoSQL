"""
Pool: Unified data structure for per-problem state in Self-Evolve.

This module provides a single, comprehensive data structure that combines:
1. Candidate pool management (deduplication, scoring, timestamp tracking)
2. Problem-level state (metadata, round history, checkpoint/resume)

Key Design Principles:
1. EARLIEST TIMESTAMP: When duplicate SQL is found, keep the earliest created_iter
   This ensures evaluation at time t only sees SQL first generated at t' <= t
2. DEDUPLICATION: By normalized SQL text AND equivalent execution results
3. COUNT TRACKING: Duplicate SQLs increment count for consistency analysis
4. CHECKPOINT/RESUME: to_dict/from_dict for serialization

Critic Modes (5 options):
1. No group (use_group_critic=False): Score each SQL individually
2. Group (use_group_critic=True, use_cluster_mode=False): Score all SQLs in one prompt
3. Group cluster no score (critic_clusters()): Filter/eliminate clusters without scoring
4. Group cluster score (use_group_critic=True, use_cluster_mode=True): Score cluster representatives
5. Pairwise reward (pairwise_reward.enabled=True): Reward model reranking

Usage:
- Iteration-Evolve: Markovian aggregation, pool tracks all candidates
- Lineage-Evolve: Critic-based scoring, pool + target tracking
"""
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
import pickle
import json
import os
from pathlib import Path

from base.structures import Problem
from utils.eval.sql_execution import compare_results as _exec_compare_results
from memory.score import (
    update_candidate_scores,
)


@dataclass
class Pool:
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
    - problem_meta: Original problem metadata (question, hint, db_path, etc.)
    - candidates: Deduplicated list of candidates with metadata
    - all_candidates: Full chronological list (before dedup) for analysis
    - rounds: Per-iteration grouping for provenance tracking
    """

    problem_meta: Dict[str, Any] = field(default_factory=dict)
    candidates: List[Dict] = field(default_factory=list)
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
    topk_tiebreak: str = field(default="newer")
    new_candidate_utility_margin: float = field(default=0.0)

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
    def from_problem(cls, problem: Dict[str, Any]) -> 'Pool':
        """Create Pool from a problem dict."""
        return cls(
            problem_meta={k: problem.get(k) for k in problem.keys()}
        )

    # =========================================================================
    # Candidate Addition (no deduplication — dynamic scoring handles duplicates)
    # =========================================================================

    def add(self, candidate: 'Candidate') -> bool:
        """
        Add a Candidate to pool (no deduplication).

        Always adds the candidate (even empty/invalid SQL) so pool size stays
        consistent with K. Returns True if valid (has result), False otherwise.
        """
        sql = candidate.sql
        exec_info = candidate.exec_info or {}
        is_syntax_valid = exec_info.get('syntax_valid', False) if sql and sql.strip() else False
        has_result = exec_info.get('has_result', False) if sql and sql.strip() else False

        candidate.syntax_only_valid = is_syntax_valid
        candidate.valid = is_syntax_valid and has_result

        self.candidates.append(candidate)
        return candidate.valid

    def add_many(self, candidates: List[Dict]) -> int:
        """Add multiple candidates. Returns count of valid ones."""
        return sum(1 for cand in candidates if self.add(cand))

    def add_candidates(
        self,
        iteration: int,
        candidates: List,
        add_to_pool: bool = True,
        source: str = None
    ):
        """
        Add candidates from a specific iteration with round tracking.

        Args:
            iteration: Current iteration number (becomes created_iter)
            candidates: List of Candidate objects
            add_to_pool: Whether to add to pool (with dedup)
            source: Optional source label (elicit/mutation/overgen)
        """
        if not candidates:
            return

        round_candidates = []
        for cand in candidates:
            if cand.created_iter == 0:
                cand.created_iter = iteration
            if source and cand.source == 'unknown':
                cand.source = source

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
        return sum(1 for c in self.candidates if c.valid)

    @property
    def size(self) -> int:
        """Total number of unique candidates in pool."""
        return len(self.candidates)

    @property
    def syntax_valid_size(self) -> int:
        """Number of syntax-valid candidates."""
        return sum(1 for c in self.candidates if c.syntax_only_valid)

    # =========================================================================
    # Candidate Retrieval
    # =========================================================================

    def get_valid(self) -> List:
        """Get all valid candidates."""
        return [c for c in self.candidates if c.valid]

    def get_invalid(self) -> List:
        """Get all invalid candidates."""
        return [c for c in self.candidates if not c.valid]

    def get_unscored_valid(self) -> List:
        """Get valid candidates that haven't been scored yet."""
        return [c for c in self.get_valid() if c.score_count == 0]

    def get_syntax_valid(self) -> List:
        """Get all syntax-valid candidates."""
        return [c for c in self.candidates if c.syntax_only_valid]

    def get_all_unscored(self) -> List:
        """Get ALL candidates that haven't been scored yet."""
        return [c for c in self.candidates if c.score_count == 0]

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

    def get_by_iter_leq(self, t: int, valid_only: bool = False) -> List:
        """
        Return candidates whose created_iter <= t.

        CRITICAL: This ensures evaluation at time t doesn't see future-generated SQL.
        """
        if t is None:
            return self.get_valid() if valid_only else list(self.candidates)
        filtered = []
        for c in self.candidates:
            if c.created_iter > t:
                continue
            if valid_only and not c.valid:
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
        deduplicate_results: bool = True,
    ) -> List[Dict]:
        """
        Get top-K candidates sorted by utility.

        Uses the utility already computed by update_scores(). No on-the-fly
        recomputation — scores are always up-to-date after each critic round.

        Args:
            k: Number of candidates to return
            t: Optional timestamp cutoff (None = use current_iter)
            valid_only: Only consider valid candidates
            deduplicate_results: Prefer one candidate per execution result/SQL
                before filling remaining slots with duplicates. This keeps greedy
                unchanged while preventing pass@K from collapsing to repeated
                variants of the same answer.

        Returns:
            Top-K candidates sorted by utility (descending)
        """
        if t is None:
            t = self.current_iter

        base = self.get_by_iter_leq(t, valid_only=valid_only)

        if not base:
            return []

        if deduplicate_results:
            from memory.score import latest_sql_representatives
            base = latest_sql_representatives(base, self._normalize_sql)

        def ranking_utility(c):
            utility = float(getattr(c, 'utility', 0.0) or 0.0)
            margin = float(getattr(self, 'new_candidate_utility_margin', 0.0) or 0.0)
            if margin > 0 and int(getattr(c, 'created_iter', 0) or 0) > 0:
                utility -= margin
            return utility

        topk_tiebreak = getattr(self, 'topk_tiebreak', 'newer')
        if topk_tiebreak == 'shorter':
            def sql_length(c):
                sql = (getattr(c, 'sql', '') or '').strip()
                return len(sql)

            base.sort(
                key=lambda c: (
                    ranking_utility(c),
                    -sql_length(c),
                    -int(getattr(c, 'created_iter', 0) or 0),
                ),
                reverse=True,
            )
        elif topk_tiebreak == 'older':
            base.sort(key=lambda c: (ranking_utility(c), -int(getattr(c, 'created_iter', 0) or 0)), reverse=True)
        else:
            base.sort(key=lambda c: (ranking_utility(c), int(getattr(c, 'created_iter', 0) or 0)), reverse=True)

        if not deduplicate_results or k <= 1:
            return base[:k]

        selected = []
        seen_keys = set()
        duplicate_backfill = []

        for cand in base:
            exec_info = getattr(cand, 'exec_info', None) or {}
            result_hash = exec_info.get('result_hash')
            sql = (getattr(cand, 'sql', '') or '').strip()
            key = ('result_hash', result_hash) if result_hash is not None else ('sql', sql)

            if key in seen_keys:
                duplicate_backfill.append(cand)
                continue

            seen_keys.add(key)
            selected.append(cand)
            if len(selected) >= k:
                return selected

        for cand in duplicate_backfill:
            selected.append(cand)
            if len(selected) >= k:
                break

        return selected


    # =========================================================================
    # Score Management (delegates to candidate_score module)
    # =========================================================================

    def update_scores(
        self,
        scored_candidates: List[Dict],
        gamma: float = 0.9,
        consistency_weight: float = 1.0,
        tau: float = 5.0,
        consistency_bonus_cap: Optional[float] = None,
        consistency_bonus_require_tau_recipient: bool = False,
        current_iter: Optional[int] = None,
    ):
        """Update confidence scores. Delegates to candidate_score module."""
        if current_iter is not None:
            self.current_iter = max(self.current_iter, current_iter)
        update_candidate_scores(
            self.candidates, scored_candidates, self.current_iter,
            self._normalize_sql, gamma, consistency_weight,
            tau=tau,
            consistency_bonus_cap=consistency_bonus_cap,
            consistency_bonus_require_tau_recipient=consistency_bonus_require_tau_recipient,
        )

    def mark_early_stop(self, iteration: int, reason: str = None):
        """Mark this problem as early stopped at given iteration."""
        self.early_stopped = True
        self.early_stop_iter = iteration
        self.early_stop_reason = reason

    # =========================================================================
    # Batch Operations (for run.py)
    # =========================================================================

    @staticmethod
    def initialize_problems(dataset: List[Dict[str, Any]]) -> List['Problem']:
        """
        Create fresh Problem list from dataset.

        Each call returns NEW Problem instances so the original dataset stays
        clean across M runs (no state pollution).
        """
        return [
            Problem(
                prompt=d.get('prompt', ''),
                schema=d.get('schema', ''),
                question=d.get('question', ''),
                hint=d.get('hint', ''),
                db_id=d.get('db_id', ''),
                db_path=d.get('db_path', ''),
                gold_sql=d.get('gold_sql', ''),
                ground_truth=d.get('ground_truth'),
                instruction=d.get('instruction', ''),
                pool=Pool.from_problem(d),
            )
            for d in dataset
        ]

    @staticmethod
    def save_all(problems: List['Problem'], checkpoint_dir: str, iteration: int):
        """
        Save all problems to checkpoint (pickle the entire list).

        Args:
            problems: List of Problem instances
            checkpoint_dir: Directory to save checkpoints
            iteration: Current iteration number
        """
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        pkl_file = checkpoint_path / f"problems_iter_{iteration}.pkl"
        with open(pkl_file, 'wb') as f:
            pickle.dump(problems, f)

    @classmethod
    def load_latest(cls, checkpoint_dir: str):
        """
        Load the latest checkpoint from directory.

        Args:
            checkpoint_dir: Directory containing checkpoint files

        Returns:
            (problems, last_iteration) or (None, -1) if no checkpoint found
        """
        import glob
        checkpoint_path = Path(checkpoint_dir)
        pattern = str(checkpoint_path / "problems_iter_*.pkl")
        checkpoints = sorted(glob.glob(pattern))
        if not checkpoints:
            return None, -1
        latest = checkpoints[-1]
        # Extract iteration number from filename
        iter_num = int(Path(latest).stem.split('_')[-1])
        with open(latest, 'rb') as f:
            problems = pickle.load(f)
        return problems, iter_num

    # =========================================================================
    # Statistics and Summary
    # =========================================================================

    def __repr__(self) -> str:
        return (
            f"Pool(total={len(self.all_candidates)}, "
            f"pool={self.size}, "
            f"valid={self.valid_size}, "
            f"rounds={len(self.rounds)})"
        )

    # =========================================================================
    # JSONL Persistence (for analysis and debugging)
    # =========================================================================

    @staticmethod
    def save_all_to_jsonl(problems: List['Problem'], output_file: str):
        """Save all problems' candidates to a single JSONL file."""
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        n_problems = 0
        n_candidates = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for prob_idx, problem in enumerate(problems):
                pool = problem.pool
                if pool is None:
                    continue

                n_problems += 1
                problem_idx = pool.problem_meta.get('global_problem_idx', prob_idx)
                for cand_idx, cand in enumerate(pool.candidates):
                    entry = {
                        'problem_idx': problem_idx,
                        'cand_idx': cand_idx,
                        'question': pool.problem_meta.get('question', ''),
                        'hint': pool.problem_meta.get('hint', ''),
                        'db_id': pool.problem_meta.get('db_id', ''),
                        'db_path': pool.problem_meta.get('db_path', ''),
                        'gold_sql': pool.problem_meta.get('gold_sql', ''),
                        'schema': pool.problem_meta.get('schema', ''),
                        'sql': cand.sql,
                        'raw_response': cand.raw_response,
                        'confidence': cand.confidence,
                        'utility': cand.utility,
                        'selection_count': cand.selection_count,
                        'consistency_bonus': cand.consistency_bonus,
                        'created_iter': cand.created_iter,
                        'valid': cand.valid,
                        'syntax_only_valid': cand.syntax_only_valid,
                        'exec_info': cand.exec_info,
                        'verifier_scores': cand.verifier_scores,
                        'verifier_raw_response': cand.verifier_raw_response,
                        'issues': cand.issues,
                        'reasoning': cand.reasoning,
                        'next_target': cand.next_target,
                        'targets': cand.targets,
                        'source': cand.source,
                        'early_stopped': pool.early_stopped,
                        'early_stop_iter': pool.early_stop_iter,
                    }
                    f.write(json.dumps(entry, ensure_ascii=False, indent=None) + '\n')
                    n_candidates += 1

        return {'problems': n_problems, 'candidates': n_candidates}

    # =========================================================================
    # Batch Operations (for run.py)
    # =========================================================================
        """
        Get final candidates from a Problem for export.

        Checks multiple sources in priority order:
        selected_candidates > top_k_candidates > candidate_history > candidates > pool

        Args:
            problem: Problem dataclass instance

        Returns:
            List of final candidates
        """
        if problem.selected_candidates:
            return problem.selected_candidates

        if problem.top_k_candidates:
            return problem.top_k_candidates

        if problem.candidate_history:
            return Pool.flatten_history(problem.candidate_history)

        if problem.candidates:
            return problem.candidates

        pool = problem.pool
        if pool is not None:
            if hasattr(pool, 'get_by_iter_leq'):
                current_iter = getattr(pool, 'current_iter', None)
                return pool.get_by_iter_leq(t=current_iter, valid_only=False)
            if hasattr(pool, 'candidates'):
                return list(pool.candidates)

        return []

    @staticmethod
    def flatten_history(history: List) -> List:
        """Flatten candidate history with SQL deduplication."""
        flat = []
        seen = set()
        for round_cands in history:
            for cand in round_cands:
                sql_text = cand.sql or cand.raw_response or ''
                norm = ' '.join(sql_text.lower().split()) if sql_text else ''
                if norm and norm in seen:
                    continue
                if norm:
                    seen.add(norm)
                flat.append(cand)
        return flat
