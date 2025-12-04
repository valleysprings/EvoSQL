"""
Candidate Pool for SQL Self-Evolve.
- Keeps ALL candidates (no deduplication)
- Each candidate has a 'valid' flag set at creation
- get_top_k returns by confidence (mixed valid/invalid)
- Final pass@K evaluation uses only valid candidates
"""
from typing import List, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class CandidatePool:
    """
    Pool of SQL candidates with scoring.
    - No deduplication to preserve diversity for maj@K
    - Keeps ALL candidates with 'valid' flag
    - get_top_k returns top-k by confidence (regardless of valid)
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
        Get top-K valid candidates by confidence only.
        For final pass@K evaluation output.
        """
        valid = self.get_valid()
        sorted_valid = sorted(valid, key=lambda x: x.get('confidence', 0), reverse=True)
        return sorted_valid[:k]

    def get_best_base(self) -> Optional[Dict]:
        """Get the candidate with highest confidence as base for over-gen."""
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda x: x.get('confidence', 0))

    def update_scores(self, scored_candidates: List[Dict]):
        """Update confidence scores for candidates by matching SQL."""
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

    def mark_invalid_zero(self):
        """Mark all invalid candidates with confidence=0."""
        for cand in self.get_invalid():
            if 'confidence' not in cand:
                cand['confidence'] = 0
                cand['verifier_scores'] = {
                    'syntax': 0, 'schema': 0, 'logic': 0,
                    'completeness': 0, 'confidence': 0
                }
