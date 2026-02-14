"""
Critic Logger.

Unified logger for the two critic sub-phases:
1. Execution phase  — SQL execution results (syntax, timeout, empty, success)
2. Scoring phase    — LLM verifier scores, mutation targets, raw responses
"""

import os
import json
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime


class CriticLogger:
    """Unified logger for execution + scoring phases."""

    def __init__(self, log_dir: str, enabled: bool = False, model_tag: str = "model"):
        self.enabled = enabled
        self.log_dir = log_dir
        self.model_tag = model_tag
        self.log_file = None
        self.call_count = 0

        # Execution stats
        self.total_executions = 0
        self.success_count = 0
        self.error_count = 0
        self.timeout_count = 0
        self.empty_count = 0

        # Scoring stats
        self.total_scored = 0

        if enabled and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            # Don't create file here; reset() or first log call will create it.
            self.log_file = os.path.join(log_dir, f'{model_tag}_critic.jsonl')

    def reset(self, suffix: str = ""):
        """Reset for a new run. Optionally change filename with suffix (e.g. '_M4')."""
        self.call_count = 0
        self.total_executions = 0
        self.success_count = 0
        self.error_count = 0
        self.timeout_count = 0
        self.empty_count = 0
        self.total_scored = 0
        if self.enabled and self.log_dir:
            self.log_file = os.path.join(self.log_dir, f'{self.model_tag}{suffix}_critic.jsonl')
            with open(self.log_file, 'w') as f:
                f.write("")

    # =========================================================================
    # Phase 1: Execution
    # =========================================================================

    def log_execution(
        self,
        problem_idx: int,
        sql: str,
        exec_info: Dict,
        db_path: str = "",
        db_id: str = "",
        iteration: int = 0,
        source: str = "unknown",
    ):
        """Log a single SQL execution result."""
        if not self.enabled or not self.log_file:
            return

        self.total_executions += 1

        if exec_info.get('timeout', False):
            self.timeout_count += 1
            status = 'timeout'
        elif not exec_info.get('syntax_valid', True):
            self.error_count += 1
            status = 'syntax_error'
        elif exec_info.get('execution_error'):
            self.error_count += 1
            status = 'runtime_error'
        elif not exec_info.get('has_result', True):
            self.empty_count += 1
            status = 'empty_result'
        else:
            self.success_count += 1
            status = 'success'

        entry = {
            'phase': 'execution',
            'execution_id': self.total_executions,
            'problem_idx': problem_idx,
            'iteration': iteration,
            'source': source,
            'timestamp': datetime.now().isoformat(),
            'db_id': db_id,
            'sql': sql,
            'status': status,
            'syntax_valid': exec_info.get('syntax_valid', False),
            'has_result': exec_info.get('has_result', False),
            'timeout': exec_info.get('timeout', False),
            'row_count': exec_info.get('num_rows', exec_info.get('row_count', 0)),
            'execution_time': exec_info.get('execution_time', 0),
            'error_message': str(exec_info.get('error_message', exec_info.get('error_msg', ''))) if exec_info.get('error_message') or exec_info.get('error_msg') else '',
            'result': exec_info.get('result'),
        }
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    # =========================================================================
    # Phase 2: Scoring
    # =========================================================================

    def log_scores(
        self,
        problem_idx: int,
        candidates: List,
        iteration: int = 0,
        phase: str = "scoring",
        db_id: str = "",
        question: str = "",
    ):
        """Log critic scores for a batch of candidates."""
        if not self.enabled or not self.log_file:
            return

        self.call_count += 1

        for cand_idx, cand in enumerate(candidates):
            scores = cand.verifier_scores or {}
            entry = {
                'phase': 'scoring',
                'call_id': self.call_count,
                'problem_idx': problem_idx,
                'cand_idx': cand_idx,
                'iteration': iteration,
                'scoring_phase': phase,
                'timestamp': datetime.now().isoformat(),
                'db_id': db_id,
                'question': question,
                'sql': cand.sql,
                'confidence': cand.confidence,
                'utility': getattr(cand, 'utility', 0.0),
                'ucb_score': getattr(cand, 'ucb_score', 0.0),
                'selection_count': getattr(cand, 'selection_count', 0),
                'consistency_bonus': getattr(cand, 'consistency_bonus', 0.0),
                'alignment_score': scores.get('alignment', 0),
                'schema_score': scores.get('schema', 0),
                'logic_score': scores.get('logic', 0),
                'completeness_score': scores.get('completeness', 0),
                'next_target': cand.next_target or '',
                'issues': cand.issues or '',
                'reasoning': cand.reasoning or '',
                'raw_response': cand.verifier_raw_response or '',
            }
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

            self.total_scored += 1

    # =========================================================================
    # Console stats (printed to ProgressLogger → stdout .log)
    # =========================================================================

    def log_scoring_stats(self, problems: List[Dict], unscored_lists: List[List], logger):
        """Log scoring statistics (target distribution, confidence, errors)."""
        exec_error_count = 0
        empty_result_count = 0
        timeout_count = 0

        for problem in problems:
            pool = problem.pool if hasattr(problem, 'pool') else None
            if not pool:
                continue
            for cand in pool.get_invalid():
                exec_info = cand.exec_info
                if exec_info.get('timeout', False):
                    timeout_count += 1
                elif exec_info.get('syntax_valid', False) and not exec_info.get('has_result', False):
                    empty_result_count += 1
                else:
                    exec_error_count += 1

        target_counts = {}
        scores = []

        for scored_list in unscored_lists:
            for cand in scored_list:
                target = cand.next_target
                if target is None:
                    target = 'PARSE_FAILED'
                target_counts[target] = target_counts.get(target, 0) + 1
                if target != 'PARSE_FAILED':
                    scores.append(cand.confidence)

        parse_failed_count = target_counts.pop('PARSE_FAILED', 0)
        none_count = target_counts.pop('NONE', 0)

        if target_counts:
            target_dist = ", ".join(f"{k}:{v}" for k, v in sorted(target_counts.items()))
            logger.detail(f"Mutation targets: {target_dist}")
        else:
            logger.detail("Mutation targets: (none)")

        if none_count > 0:
            logger.detail(f"Model says OK:    NONE:{none_count}")

        logger.detail(
            f"Errors (conf=0):  EXEC_ERROR:{exec_error_count}, "
            f"EMPTY_RESULT:{empty_result_count}, TIMEOUT:{timeout_count}, "
            f"PARSE_FAILED:{parse_failed_count}"
        )

        if scores:
            avg_conf = sum(scores) / len(scores)
            high_conf = sum(1 for s in scores if s >= 8)
            low_conf = sum(1 for s in scores if s < 5)
            logger.detail(f"Confidence stats: avg={avg_conf:.1f}, high(>=8):{high_conf}, low(<5):{low_conf}")

    # =========================================================================
    # Summary / Stats
    # =========================================================================

    def log_summary(self):
        """Log summary statistics."""
        if self.enabled and self.log_file:
            print(f"[Debug] Critic log: {self.log_file}")
            print(f"        Executions: {self.total_executions} (ok:{self.success_count} err:{self.error_count} "
                  f"timeout:{self.timeout_count} empty:{self.empty_count})")
            print(f"        Scored: {self.total_scored} candidates")

    def get_stats(self) -> Dict[str, Any]:
        """Get logging statistics."""
        return {
            'call_count': self.call_count,
            'total_executions': self.total_executions,
            'success_count': self.success_count,
            'error_count': self.error_count,
            'timeout_count': self.timeout_count,
            'empty_count': self.empty_count,
            'total_scored': self.total_scored,
            'log_file': self.log_file,
        }

    def get_success_rate(self) -> float:
        """Get execution success rate."""
        if self.total_executions == 0:
            return 0.0
        return self.success_count / self.total_executions
