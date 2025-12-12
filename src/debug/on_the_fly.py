"""
On-the-fly debugger for detecting high-confidence wrong predictions.

Usage:
    debugger = OnTheFlyDebugger(
        log_dir='logs/debug',
        config={
            'limit_prefix': 'limit200',
            'version': 'v3',
            'dataset': 'bird',
            'method': 'origin',
            'model': 'qwen3-30b',
        }
    )

    # After scoring candidates
    debugger.check_candidates(problems, iteration=0)
"""

import os
import json
import sqlite3
from datetime import datetime
from typing import List, Dict, Any, Optional
from collections import defaultdict

from utils.parsing_utils import extract_sql_from_response


def execute_sql(sql: str, db_path: str, timeout: int = 30) -> Optional[List]:
    """Execute SQL and return results."""
    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        conn.close()
        return result
    except Exception as e:
        return None


class OnTheFlyDebugger:
    """
    Real-time detector for high-confidence wrong predictions.

    Detects:
    1. NONE target (model says correct) but actually wrong
    2. High confidence (>=threshold) but execution result differs from majority
    3. Verifier scores inconsistency (e.g., high syntax but parse failed)

    Log directory structure:
        logs/debug/{limit_prefix}/{version}/{dataset}/{method}/{model}/debug.jsonl
    """

    def __init__(
        self,
        log_dir: str = 'logs/debug',
        confidence_threshold: float = 8.0,
        enabled: bool = True,
        eval_func = None,  # Optional: function to evaluate SQL correctness
        config: Dict[str, str] = None,  # Config for directory structure
    ):
        """
        Initialize debugger.

        Args:
            log_dir: Base directory for debug logs
            confidence_threshold: Threshold for "high confidence"
            enabled: Whether debugging is enabled
            eval_func: Optional function(pred_sql, gold_sql, db_path) -> bool
            config: Dict with keys: limit_prefix, version, dataset, method, model
        """
        self.base_log_dir = log_dir
        self.confidence_threshold = confidence_threshold
        self.enabled = enabled
        self.eval_func = eval_func
        self.config = config or {}

        # Session tracking
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = None
        self.stats = defaultdict(int)

        if enabled:
            # Build directory path: logs/debug/{limit_prefix}/{version}/{dataset}/{method}/{model}/
            path_parts = [log_dir]
            for key in ['limit_prefix', 'version', 'dataset', 'method', 'model']:
                if key in self.config and self.config[key]:
                    path_parts.append(str(self.config[key]))

            self.log_dir = os.path.join(*path_parts)
            os.makedirs(self.log_dir, exist_ok=True)
            self.log_file = os.path.join(self.log_dir, f"debug.jsonl")
            print(f"[Debug] On-the-fly debugger enabled, logging to: {self.log_file}")

    def _log(self, data: Dict):
        """Write log entry."""
        if not self.enabled or not self.log_file:
            return
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(data, ensure_ascii=False, default=str) + '\n')

    def _get_gold_result(self, gold_sql: str, db_path: str) -> Optional[List]:
        """Execute gold SQL and return result."""
        if not gold_sql or not db_path:
            return None
        return execute_sql(gold_sql, db_path)

    def check_candidates(
        self,
        problems: List[Dict],
        iteration: int,
        phase: str = "score"
    ) -> Dict[str, int]:
        """
        Check candidates for potential issues after scoring.

        Args:
            problems: List of problem dicts with pool
            iteration: Current iteration number
            phase: Phase name for logging

        Returns:
            Dict with counts of different issue types
        """
        if not self.enabled:
            return {}

        issues = {
            'high_conf_none_suspicious': 0,  # NONE with high conf but might be wrong
            'high_conf_minority_result': 0,  # High conf but result differs from majority
            'score_inconsistency': 0,        # Verifier scores don't make sense
            'total_checked': 0,
        }

        for prob_idx, problem in enumerate(problems):
            pool = problem.get('pool')
            if not pool:
                continue

            candidates = pool.candidates if hasattr(pool, 'candidates') else []
            gold_sql = problem.get('gold_sql', '')
            db_path = problem.get('db_path', '')

            # Get gold result
            gold_result = self._get_gold_result(gold_sql, db_path)
            gold_result_key = self._normalize_result(gold_result)

            # Get result distribution for majority voting
            result_counts = defaultdict(int)
            for cand in candidates:
                if cand.get('valid', False):
                    result = cand.get('exec_info', {}).get('result')
                    result_key = self._normalize_result(result)
                    if result_key:
                        result_counts[result_key] += 1

            # Find majority result
            majority_result = None
            majority_count = 0
            for result_key, count in result_counts.items():
                if count > majority_count:
                    majority_result = result_key
                    majority_count = count

            for cand in candidates:
                issues['total_checked'] += 1
                confidence = cand.get('confidence', 0)
                next_target = cand.get('next_target')
                verifier_scores = cand.get('verifier_scores', {})

                # Check 1: High confidence NONE - is it really correct?
                if next_target == 'NONE' and confidence >= self.confidence_threshold:
                    cand_result = cand.get('exec_info', {}).get('result')
                    cand_result_key = self._normalize_result(cand_result)

                    # Compare with gold result if available
                    is_wrong = False
                    if gold_result_key and cand_result_key:
                        is_wrong = (cand_result_key != gold_result_key)

                    # Also check if differs from majority (suspicious)
                    differs_from_majority = (majority_result and cand_result_key != majority_result)

                    if is_wrong or differs_from_majority:
                        issues['high_conf_none_suspicious'] += 1
                        self._log_issue(
                            'HIGH_CONF_NONE_WRONG' if is_wrong else 'HIGH_CONF_NONE_MINORITY',
                            prob_idx, cand, problem, iteration, phase,
                            extra={
                                'gold_sql': gold_sql[:300],
                                'gold_result_preview': str(gold_result)[:200] if gold_result else None,
                                'cand_result_preview': str(cand_result)[:200] if cand_result else None,
                                'majority_count': majority_count,
                                'total_valid': len([c for c in candidates if c.get('valid')]),
                                'matches_gold': not is_wrong,
                                'matches_majority': not differs_from_majority,
                            }
                        )

                    # If we have eval_func, also use it for verification
                    if self.eval_func and gold_sql and db_path and not is_wrong:
                        pred_sql = cand.get('sql', '')
                        is_correct = self.eval_func(pred_sql, gold_sql, db_path)
                        if not is_correct:
                            issues['high_conf_none_suspicious'] += 1
                            self._log_issue(
                                'HIGH_CONF_NONE_WRONG_EVAL',
                                prob_idx, cand, problem, iteration, phase,
                                extra={
                                    'gold_sql': gold_sql[:300],
                                    'gold_result_preview': str(gold_result)[:200] if gold_result else None,
                                }
                            )

                # Check 2: High confidence but minority result
                if confidence >= self.confidence_threshold and cand.get('valid', False):
                    cand_result = cand.get('exec_info', {}).get('result')
                    cand_result_key = self._normalize_result(cand_result)

                    if majority_result and cand_result_key and cand_result_key != majority_result:
                        # High confidence but not majority result
                        if majority_count >= 3:  # Only flag if majority is significant
                            issues['high_conf_minority_result'] += 1
                            self._log_issue(
                                'HIGH_CONF_MINORITY',
                                prob_idx, cand, problem, iteration, phase,
                                extra={
                                    'majority_count': majority_count,
                                    'cand_result_preview': str(cand_result)[:100] if cand_result else None,
                                    'gold_result_preview': str(gold_result)[:100] if gold_result else None,
                                }
                            )

                # Check 3: Score inconsistency
                if verifier_scores:
                    syntax = verifier_scores.get('syntax', 0)
                    schema = verifier_scores.get('schema', 0)
                    logic = verifier_scores.get('logic', 0)

                    # High overall but low component scores
                    if confidence >= 9 and (syntax < 7 or schema < 7 or logic < 7):
                        issues['score_inconsistency'] += 1
                        self._log_issue(
                            'SCORE_INCONSISTENCY',
                            prob_idx, cand, problem, iteration, phase
                        )

        # Log summary
        if any(v > 0 for k, v in issues.items() if k != 'total_checked'):
            self._log({
                'type': 'SUMMARY',
                'iteration': iteration,
                'phase': phase,
                'issues': dict(issues),
                'timestamp': datetime.now().isoformat(),
            })
            print(f"[Debug] Iteration {iteration} issues: "
                  f"NONE_suspicious={issues['high_conf_none_suspicious']}, "
                  f"minority_result={issues['high_conf_minority_result']}, "
                  f"score_inconsistent={issues['score_inconsistency']}")

        # Update global stats
        for k, v in issues.items():
            self.stats[k] += v

        return issues

    def _log_issue(
        self,
        issue_type: str,
        prob_idx: int,
        cand: Dict,
        problem: Dict,
        iteration: int,
        phase: str,
        extra: Dict = None
    ):
        """Log a detected issue with details."""
        # Extract clean SQL (remove comments, code blocks, etc.)
        raw_sql = cand.get('sql', '') or cand.get('raw_response', '')
        clean_sql = extract_sql_from_response(raw_sql) if raw_sql else ''

        entry = {
            'type': issue_type,
            'iteration': iteration,
            'phase': phase,
            'prob_idx': prob_idx,
            'db_id': problem.get('db_id', ''),
            'confidence': cand.get('confidence', 0),
            'next_target': cand.get('next_target'),
            'verifier_scores': cand.get('verifier_scores', {}),
            'pred_sql': clean_sql,  # No truncation, use clean SQL
            'question': problem.get('question', problem.get('orig_prompt', ''))[:300],
            'issues_text': cand.get('issues', ''),
            'timestamp': datetime.now().isoformat(),
        }
        if extra:
            entry.update(extra)
        self._log(entry)

    def _normalize_result(self, result) -> Optional[str]:
        """Normalize result for comparison."""
        if result is None:
            return None
        try:
            # Convert to sorted tuple of tuples for consistent hashing
            normalized = []
            for row in result:
                if isinstance(row, (list, tuple)):
                    normalized.append(tuple(str(x) for x in row))
                else:
                    normalized.append((str(row),))
            return str(tuple(sorted(normalized)))
        except:
            return None

    def print_summary(self):
        """Print summary of all detected issues."""
        if not self.enabled:
            return

        print(f"\n{'='*60}")
        print(f"[Debug] Session Summary")
        print(f"{'='*60}")
        print(f"  Total candidates checked: {self.stats['total_checked']}")
        print(f"  High-conf NONE suspicious: {self.stats['high_conf_none_suspicious']}")
        print(f"  High-conf minority result: {self.stats['high_conf_minority_result']}")
        print(f"  Score inconsistencies: {self.stats['score_inconsistency']}")
        print(f"  Log file: {self.log_file}")
        print(f"{'='*60}\n")


def create_eval_func(timeout: int = 30):
    """
    Create an evaluation function for checking SQL correctness.

    Returns a function that takes (pred_sql, gold_sql, db_path) and returns bool.
    """
    try:
        from func_timeout import func_timeout, FunctionTimedOut
        import sys
        import os
        # Try to import exec_eval
        rewards_dir = os.path.join(os.path.dirname(__file__), '..', 'rewards')
        if rewards_dir not in sys.path:
            sys.path.insert(0, rewards_dir)
        from exec_eval import eval_exec_match

        def eval_func(pred_sql: str, gold_sql: str, db_path: str) -> bool:
            try:
                result = func_timeout(
                    timeout=timeout,
                    func=eval_exec_match,
                    args=(db_path, pred_sql, gold_sql),
                    kwargs={
                        'plug_value': False,
                        'keep_distinct': False,
                        'progress_bar_for_each_datapoint': False
                    }
                )
                return result == 'Match'
            except:
                return False

        return eval_func
    except ImportError as e:
        print(f"[Debug] Warning: Could not create eval_func: {e}")
        return None
