"""
Candidate Pool for V3 Hybrid Self-Evolve.

NOTE: This is V3-specific. V1/V2 use simple list storage in problem['candidates'].

Features:
- Keeps ALL candidates (no deduplication)
- Each candidate has a 'valid' flag set at creation
- Supports confidence scores from LLM verifier
- get_top_k returns by confidence (mixed valid/invalid)
- Final pass@K evaluation uses only valid candidates
- Greedy selection uses result clustering to break ties
"""
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from collections import Counter


def _normalize_result(result) -> Optional[tuple]:
    """
    Normalize SQL execution result for comparison.
    Converts to tuple of tuples for hashability.
    """
    if result is None:
        return None
    try:
        normalized = []
        for row in result:
            if isinstance(row, (list, tuple)):
                normalized.append(tuple(row))
            else:
                normalized.append((row,))
        return tuple(sorted(normalized))  # Sort for order-independent comparison
    except:
        return None


def _normalize_sql(sql: str) -> str:
    """Normalize SQL for deduplication (strip whitespace, lowercase)."""
    if not sql:
        return ""
    return ' '.join(sql.lower().split())


@dataclass
class CandidatePool:
    """
    Pool of SQL candidates with scoring and deduplication.

    Features:
    - Deduplication by normalized SQL text
    - When duplicate found: increment count, keep best exec_info
    - Confidence scores are averaged across duplicates
    - get_top_k returns unique candidates sorted by confidence
    """

    candidates: List[Dict] = field(default_factory=list)
    _sql_index: Dict[str, int] = field(default_factory=dict)  # normalized_sql -> index in candidates

    def add(self, candidate: Dict) -> bool:
        """
        Add a candidate to pool with deduplication.

        If SQL already exists:
        - Increment count
        - Keep exec_info with result (prefer has_result=True)
        - Scores will be averaged when updated

        Returns True if valid (has result), False otherwise.
        """
        exec_info = candidate.get('exec_info', {})
        is_syntax_valid = exec_info.get('syntax_valid', False)
        has_result = exec_info.get('has_result', False)

        candidate['syntax_only_valid'] = is_syntax_valid
        candidate['valid'] = is_syntax_valid and has_result

        # Normalize SQL for deduplication
        sql = candidate.get('sql', '')
        norm_sql = _normalize_sql(sql)

        if norm_sql and norm_sql in self._sql_index:
            # Duplicate found - update existing
            idx = self._sql_index[norm_sql]
            existing = self.candidates[idx]
            existing['count'] = existing.get('count', 1) + 1

            # Keep exec_info with result (prefer has_result=True)
            if has_result and not existing.get('valid', False):
                existing['exec_info'] = exec_info
                existing['valid'] = True
                existing['syntax_only_valid'] = is_syntax_valid

            # Track sources (which iterations generated this SQL)
            sources = existing.get('sources', [existing.get('source', 'unknown')])
            new_source = candidate.get('source', 'unknown')
            if new_source not in sources:
                sources.append(new_source)
            existing['sources'] = sources

            return existing['valid']
        else:
            # New SQL - add to pool
            candidate['count'] = 1
            candidate['sources'] = [candidate.get('source', 'unknown')]
            self.candidates.append(candidate)
            if norm_sql:
                self._sql_index[norm_sql] = len(self.candidates) - 1
            return candidate['valid']

    def add_many(self, candidates: List[Dict]) -> int:
        """Add multiple candidates. Returns count of valid ones."""
        valid_count = 0
        for cand in candidates:
            if self.add(cand):
                valid_count += 1
        return valid_count

    @property
    def valid_size(self) -> int:
        """Number of valid candidates."""
        return sum(1 for c in self.candidates if c.get('valid', False))

    @property
    def size(self) -> int:
        """Total number of candidates."""
        return len(self.candidates)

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
        """Get all syntax-valid candidates (relaxed: syntax OK, may have empty result)."""
        return [c for c in self.candidates if c.get('syntax_only_valid', False)]

    def get_unscored_syntax_valid(self) -> List[Dict]:
        """Get syntax-valid candidates that haven't been scored yet."""
        return [c for c in self.get_syntax_valid() if 'confidence' not in c]

    def get_all_unscored(self) -> List[Dict]:
        """Get ALL candidates that haven't been scored yet (including syntax errors)."""
        return [c for c in self.candidates if 'confidence' not in c]

    @property
    def syntax_valid_size(self) -> int:
        """Number of syntax-valid candidates."""
        return sum(1 for c in self.candidates if c.get('syntax_only_valid', False))

    def get_top_k(self, k: int) -> List[Dict]:
        """
        Get top-K candidates:
        1. First: all valid sorted by confidence
        2. If not enough: supplement with invalid sorted by confidence
        """
        valid = self.get_valid()
        invalid = self.get_invalid()

        sorted_valid = sorted(valid, key=lambda x: x.get('confidence', 0), reverse=True)
        sorted_invalid = sorted(invalid, key=lambda x: x.get('confidence', 0), reverse=True)

        # Take all valid first, then invalid by confidence
        result = sorted_valid[:k]
        if len(result) < k:
            result.extend(sorted_invalid[:k - len(result)])

        return result

    def get_top_k_valid(self, k: int) -> List[Dict]:
        """
        Get top-K valid candidates by confidence, using count as tiebreaker.

        Sort order:
        1. confidence (descending) - higher confidence first
        2. count (descending) - more frequently generated SQL first (tiebreaker)

        Since candidates are already deduplicated by SQL, this returns unique SQLs.
        """
        valid = self.get_valid()
        if not valid:
            return []

        # Sort by (confidence DESC, count DESC)
        sorted_valid = sorted(
            valid,
            key=lambda x: (x.get('confidence', 0), x.get('count', 1)),
            reverse=True
        )

        return sorted_valid[:k]

    def get_best_base(self) -> Optional[Dict]:
        """Get the candidate with highest confidence as base for over-gen."""
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda x: x.get('confidence', 0))

    def update_scores(self, scored_candidates: List[Dict]):
        """
        Update confidence scores with incremental averaging.

        If same SQL scored multiple times:
        - confidence/verifier_scores: incremental mean update
        - reasoning/issues: concatenate with separator
        - targets: merge unique values
        """
        # Build score map using normalized SQL
        score_map = {}
        for c in scored_candidates:
            sql = c.get('sql', '')
            norm_sql = _normalize_sql(sql)
            if norm_sql:
                score_map[norm_sql] = c

        for cand in self.candidates:
            sql = cand.get('sql', '')
            norm_sql = _normalize_sql(sql)
            if norm_sql and norm_sql in score_map:
                scored = score_map[norm_sql]
                new_conf = scored.get('confidence', 0)
                new_scores = scored.get('verifier_scores', {})

                # Incremental mean update: new_mean = old_mean + (new_value - old_mean) / n
                score_count = cand.get('score_count', 0) + 1
                cand['score_count'] = score_count

                if score_count == 1:
                    # First score - just set
                    cand['confidence'] = new_conf
                    cand['verifier_scores'] = new_scores.copy()
                else:
                    # Incremental update
                    old_conf = cand.get('confidence', 0)
                    cand['confidence'] = old_conf + (new_conf - old_conf) / score_count

                    # Update each verifier score incrementally
                    old_scores = cand.get('verifier_scores', {})
                    for key in ['syntax', 'schema', 'logic', 'completeness']:
                        old_val = old_scores.get(key, 0)
                        new_val = new_scores.get(key, 0)
                        old_scores[key] = old_val + (new_val - old_val) / score_count
                    # Recalculate confidence from averaged scores
                    old_scores['confidence'] = cand['confidence']
                    cand['verifier_scores'] = old_scores

                # Targets: merge unique values
                existing_targets = cand.get('targets', [])
                new_target = scored.get('next_target')
                if new_target and new_target not in existing_targets:
                    existing_targets.append(new_target)
                cand['targets'] = existing_targets
                cand['next_target'] = new_target  # Keep latest

                # Text fields: concatenate with separator
                if scored.get('issues'):
                    old_issues = cand.get('issues', '')
                    new_issues = scored['issues']
                    if old_issues and new_issues not in old_issues:
                        cand['issues'] = f"{old_issues} | {new_issues}"
                    else:
                        cand['issues'] = new_issues

                if scored.get('reasoning'):
                    old_reasoning = cand.get('reasoning', '')
                    new_reasoning = scored['reasoning']
                    if old_reasoning and new_reasoning not in old_reasoning:
                        cand['reasoning'] = f"{old_reasoning} | {new_reasoning}"
                    else:
                        cand['reasoning'] = new_reasoning

                if 'verifier_raw_response' in scored:
                    cand['verifier_raw_response'] = scored['verifier_raw_response']

    def mark_invalid_zero(self):
        """Mark all invalid candidates with confidence=0."""
        for cand in self.get_invalid():
            if 'confidence' not in cand:
                cand['confidence'] = 0
                cand['verifier_scores'] = {
                    'syntax': 0, 'schema': 0, 'logic': 0,
                    'completeness': 0, 'confidence': 0
                }
