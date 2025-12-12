"""
Candidate Pool for SQL Self-Evolve.
- Keeps ALL candidates (no deduplication)
- Each candidate has a 'valid' flag set at creation
- get_top_k returns by confidence (mixed valid/invalid)
- Final pass@K evaluation uses only valid candidates
- Greedy selection uses result clustering to break ties
"""
from typing import List, Dict, Optional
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


@dataclass
class CandidatePool:
    """
    Pool of SQL candidates with scoring.
    - No deduplication to preserve diversity for maj@K
    - Keeps ALL candidates with 'valid' flag
    - get_top_k returns top-k by confidence (regardless of valid)
    - Greedy selection breaks ties using result clustering (majority vote)
    """

    candidates: List[Dict] = field(default_factory=list)

    def add(self, candidate: Dict) -> bool:
        """
        Add a candidate to pool with 'valid' flag.
        Returns True if valid, False if invalid.
        """
        exec_info = candidate.get('exec_info', {})
        is_valid = (exec_info.get('syntax_valid', False)
                   and exec_info.get('has_result', False))
        candidate['valid'] = is_valid
        self.candidates.append(candidate)
        return is_valid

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
        Get top-K valid candidates by confidence, with result clustering for ties.

        When multiple candidates have the same confidence, prefer the one whose
        execution result appears most frequently among all candidates at that
        confidence level (majority vote). This helps select the most likely
        correct answer when the verifier gives the same score to multiple candidates.
        """
        valid = self.get_valid()
        if not valid:
            return []

        # Group by confidence
        conf_groups = {}
        for cand in valid:
            conf = cand.get('confidence', 0)
            if conf not in conf_groups:
                conf_groups[conf] = []
            conf_groups[conf].append(cand)

        # Sort confidence levels descending
        sorted_confs = sorted(conf_groups.keys(), reverse=True)

        result = []
        for conf in sorted_confs:
            if len(result) >= k:
                break

            group = conf_groups[conf]

            if len(group) == 1:
                # No tie, just add
                result.append(group[0])
            else:
                # Tie at this confidence level - use result clustering
                # Count result frequencies
                result_counts = Counter()
                result_to_cands = {}

                for cand in group:
                    exec_result = cand.get('exec_info', {}).get('result')
                    norm_result = _normalize_result(exec_result)
                    if norm_result is not None:
                        result_counts[norm_result] += 1
                        if norm_result not in result_to_cands:
                            result_to_cands[norm_result] = []
                        result_to_cands[norm_result].append(cand)

                # Sort by frequency (most common first), then add candidates
                for norm_result, count in result_counts.most_common():
                    if len(result) >= k:
                        break
                    for cand in result_to_cands[norm_result]:
                        if len(result) >= k:
                            break
                        if cand not in result:
                            result.append(cand)

                # Add any remaining candidates (those with None results)
                for cand in group:
                    if len(result) >= k:
                        break
                    if cand not in result:
                        result.append(cand)

        return result[:k]

    def get_best_base(self) -> Optional[Dict]:
        """Get the candidate with highest confidence as base for over-gen."""
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda x: x.get('confidence', 0))

    def update_scores(self, scored_candidates: List[Dict]):
        """Update confidence scores and next_target for candidates by matching SQL."""
        score_map = {}
        for c in scored_candidates:
            sql = c.get('sql', '')
            score_map[sql] = c

        for cand in self.candidates:
            sql = cand.get('sql', '')
            if sql in score_map:
                scored = score_map[sql]
                cand['confidence'] = scored.get('confidence', 0)
                cand['verifier_scores'] = scored.get('verifier_scores', {})
                # New: also update next_target, issues, and verifier_raw_response
                if 'next_target' in scored:
                    cand['next_target'] = scored['next_target']
                if 'issues' in scored:
                    cand['issues'] = scored['issues']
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
