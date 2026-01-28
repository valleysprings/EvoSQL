"""
Critic Logger.

Logs LLM verifier/critic information including:
- Verifier scores (syntax, schema, logic, completeness, confidence)
- Selected mutation targets
- Raw verifier responses
"""

import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime


class CriticLogger:
    """Logger for critic/verifier scoring information."""

    def __init__(self, log_dir: str, enabled: bool = False, model_tag: str = "model"):
        self.enabled = enabled
        self.log_dir = log_dir
        self.log_file = None
        self.call_count = 0
        self.total_scored = 0

        if enabled and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log_file = os.path.join(log_dir, f'{model_tag}.jsonl')
            # Write header
            with open(self.log_file, 'w') as f:
                f.write(f"# Critic Score Log - {datetime.now().isoformat()}\n")

    def log_scores(
        self,
        problem_idx: int,
        candidates: List[Dict],
        iteration: int = 0,
        phase: str = "scoring",
        db_id: str = "",
        question: str = "",
    ):
        """
        Log critic scores for a batch of candidates.

        Args:
            problem_idx: Index of the problem
            candidates: List of candidates with verifier scores
            iteration: Current iteration
            phase: Phase name (e.g., "elicit", "mutation")
            db_id: Database ID
            question: Original question
        """
        if not self.enabled or not self.log_file:
            return

        self.call_count += 1

        for cand_idx, cand in enumerate(candidates):
            scores = cand.get('verifier_scores', {})
            entry = {
                'call_id': self.call_count,
                'problem_idx': problem_idx,
                'cand_idx': cand_idx,
                'iteration': iteration,
                'phase': phase,
                'timestamp': datetime.now().isoformat(),
                'db_id': db_id,
                'question': question,
                'sql': cand.get('sql', ''),
                'confidence': cand.get('confidence', 0),
                'syntax_score': scores.get('syntax', 0),
                'schema_score': scores.get('schema', 0),
                'logic_score': scores.get('logic', 0),
                'completeness_score': scores.get('completeness', 0),
                'next_target': cand.get('next_target', ''),
                'issues': cand.get('issues', ''),
                'reasoning': cand.get('reasoning', ''),
                'raw_response': cand.get('verifier_raw_response', ''),
            }
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

            self.total_scored += 1

    def log_batch(
        self,
        problems: List[Dict],
        iteration: int = 0,
        phase: str = "scoring",
    ):
        """
        Log critic scores for all problems in a batch.

        Args:
            problems: List of problem dicts with candidates
            iteration: Current iteration
            phase: Phase name
        """
        if not self.enabled or not self.log_file:
            return

        for prob_idx, problem in enumerate(problems):
            pool = problem.get('pool')
            if pool:
                # Get recently scored candidates
                candidates = [c for c in pool.candidates if 'verifier_scores' in c]
            else:
                candidates = problem.get('candidates', [])

            if candidates:
                self.log_scores(
                    problem_idx=prob_idx,
                    candidates=candidates,
                    iteration=iteration,
                    phase=phase,
                    db_id=problem.get('db_id', ''),
                    question=problem.get('question', problem.get('orig_prompt', '')),
                )

    def log_summary(self):
        """Log summary statistics."""
        if self.enabled and self.log_file:
            print(f"[Debug] Critic scores logged to: {self.log_file} ({self.total_scored} candidates)")

    def get_stats(self) -> Dict[str, Any]:
        """Get logging statistics."""
        return {
            'call_count': self.call_count,
            'total_scored': self.total_scored,
            'log_file': self.log_file,
        }
