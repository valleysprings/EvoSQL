#!/usr/bin/env python3
"""
Checkpoint analyzer for offline analysis of verifier performance.

Usage:
    python -m debug.checkpoint_analyzer --checkpoint path/to/checkpoint.pkl

Or programmatically:
    analyzer = CheckpointAnalyzer()
    stats = analyzer.analyze(checkpoint_path)
    analyzer.print_report(stats)
"""

import pickle
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime


class CheckpointAnalyzer:
    """
    Analyze checkpoint files to understand verifier performance.

    Compares:
    1. Model confidence vs actual correctness (against ground truth)
    2. NONE targets (model thinks correct) accuracy
    3. Mutation target distribution and effectiveness
    4. False positive patterns (high confidence but wrong)
    """

    def __init__(
        self,
        eval_timeout: int = 30,
        log_dir: str = 'logs/debug',
    ):
        """
        Initialize analyzer.

        Args:
            eval_timeout: Timeout for SQL execution evaluation
            log_dir: Directory for output files
        """
        self.eval_timeout = eval_timeout
        self.log_dir = log_dir
        self.eval_func = self._create_eval_func()

    def _create_eval_func(self):
        """Create evaluation function if possible."""
        try:
            from func_timeout import func_timeout, FunctionTimedOut
            rewards_dir = os.path.join(os.path.dirname(__file__), '..', 'rewards')
            if rewards_dir not in sys.path:
                sys.path.insert(0, rewards_dir)
            from exec_eval import eval_exec_match

            timeout = self.eval_timeout

            def eval_func(pred_sql: str, gold_sql: str, db_path: str) -> str:
                """Returns 'Match', 'Mismatch', or error string."""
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
                    return result
                except FunctionTimedOut:
                    return 'Timeout'
                except Exception as e:
                    return f'Error: {str(e)[:50]}'

            return eval_func
        except ImportError as e:
            print(f"[Warning] Could not create eval_func: {e}")
            return None

    def load_checkpoint(self, path: str) -> List[Dict]:
        """Load checkpoint file."""
        # Add necessary paths for unpickling
        self_evolve_dir = os.path.join(os.path.dirname(__file__), '..', 'self-evolve')
        if self_evolve_dir not in sys.path:
            sys.path.insert(0, self_evolve_dir)

        with open(path, 'rb') as f:
            return pickle.load(f)

    def analyze(
        self,
        checkpoint_path: str,
        sample_false_positives: int = 20,
        evaluate_correctness: bool = True,
    ) -> Dict:
        """
        Analyze checkpoint for verifier performance.

        Args:
            checkpoint_path: Path to checkpoint file
            sample_false_positives: Max false positives to store details
            evaluate_correctness: Whether to evaluate against ground truth

        Returns:
            Dict with analysis results
        """
        print(f"Loading checkpoint: {checkpoint_path}")
        problems = self.load_checkpoint(checkpoint_path)
        print(f"Loaded {len(problems)} problems")

        stats = {
            'checkpoint_path': checkpoint_path,
            'num_problems': len(problems),
            'timestamp': datetime.now().isoformat(),

            # Overall counts
            'total_candidates': 0,
            'total_valid': 0,

            # NONE target analysis
            'none_target': {
                'total': 0,
                'correct': 0,
                'incorrect': 0,
                'not_evaluated': 0,
            },

            # Mutation target analysis
            'mutation_target': {
                'total': 0,
                'correct': 0,  # Actually correct (unnecessary mutation)
                'incorrect': 0,  # Actually wrong (mutation needed)
                'not_evaluated': 0,
                'by_target': defaultdict(lambda: {'total': 0, 'correct': 0, 'incorrect': 0}),
            },

            # Confidence distribution
            'confidence_distribution': defaultdict(lambda: {
                'total': 0, 'correct': 0, 'incorrect': 0, 'not_evaluated': 0
            }),

            # False positives (high conf, NONE, but wrong)
            'false_positives': [],

            # Score distribution
            'score_distributions': {
                'syntax': defaultdict(int),
                'schema': defaultdict(int),
                'logic': defaultdict(int),
                'completeness': defaultdict(int),
            },
        }

        for prob_idx, problem in enumerate(problems):
            pool = problem.get('pool')
            if not pool:
                continue

            candidates = pool.candidates if hasattr(pool, 'candidates') else []
            gold_sql = problem.get('gold_sql', '')
            db_path = problem.get('db_path', '')

            for cand in candidates:
                stats['total_candidates'] += 1
                if cand.get('valid', False):
                    stats['total_valid'] += 1

                pred_sql = cand.get('sql', '')
                confidence = cand.get('confidence', 0)
                next_target = cand.get('next_target')
                verifier_scores = cand.get('verifier_scores', {})

                # Evaluate correctness if possible
                is_correct = None
                exec_result = None
                if evaluate_correctness and self.eval_func and pred_sql and gold_sql and db_path:
                    exec_result = self.eval_func(pred_sql, gold_sql, db_path)
                    is_correct = exec_result == 'Match'

                # Confidence bucket
                conf_bucket = int(confidence)
                if is_correct is True:
                    stats['confidence_distribution'][conf_bucket]['correct'] += 1
                elif is_correct is False:
                    stats['confidence_distribution'][conf_bucket]['incorrect'] += 1
                else:
                    stats['confidence_distribution'][conf_bucket]['not_evaluated'] += 1
                stats['confidence_distribution'][conf_bucket]['total'] += 1

                # NONE target analysis
                if next_target == 'NONE':
                    stats['none_target']['total'] += 1
                    if is_correct is True:
                        stats['none_target']['correct'] += 1
                    elif is_correct is False:
                        stats['none_target']['incorrect'] += 1
                        # False positive
                        if confidence >= 8 and len(stats['false_positives']) < sample_false_positives:
                            stats['false_positives'].append({
                                'prob_idx': prob_idx,
                                'confidence': confidence,
                                'verifier_scores': verifier_scores,
                                'pred_sql': pred_sql[:300],
                                'gold_sql': gold_sql[:300],
                                'exec_result': exec_result,
                                'question': problem.get('orig_prompt', '')[:300],
                                'issues': cand.get('issues', ''),
                            })
                    else:
                        stats['none_target']['not_evaluated'] += 1

                # Mutation target analysis
                elif next_target is not None:
                    stats['mutation_target']['total'] += 1
                    stats['mutation_target']['by_target'][next_target]['total'] += 1

                    if is_correct is True:
                        stats['mutation_target']['correct'] += 1
                        stats['mutation_target']['by_target'][next_target]['correct'] += 1
                    elif is_correct is False:
                        stats['mutation_target']['incorrect'] += 1
                        stats['mutation_target']['by_target'][next_target]['incorrect'] += 1
                    else:
                        stats['mutation_target']['not_evaluated'] += 1

                # Score distributions
                for score_type in ['syntax', 'schema', 'logic', 'completeness']:
                    score = verifier_scores.get(score_type, 0)
                    stats['score_distributions'][score_type][int(score)] += 1

            if (prob_idx + 1) % 50 == 0:
                print(f"  Processed {prob_idx + 1}/{len(problems)} problems...")

        # Convert defaultdicts for JSON serialization
        stats['confidence_distribution'] = dict(stats['confidence_distribution'])
        stats['mutation_target']['by_target'] = dict(stats['mutation_target']['by_target'])
        for k in stats['score_distributions']:
            stats['score_distributions'][k] = dict(stats['score_distributions'][k])

        return stats

    def print_report(self, stats: Dict):
        """Print analysis report."""
        print("\n" + "=" * 70)
        print("VERIFIER PERFORMANCE ANALYSIS REPORT")
        print("=" * 70)

        print(f"\n[Checkpoint Info]")
        print(f"  Path: {stats['checkpoint_path']}")
        print(f"  Problems: {stats['num_problems']}")
        print(f"  Total candidates: {stats['total_candidates']}")
        print(f"  Valid candidates: {stats['total_valid']}")

        # NONE target analysis
        none = stats['none_target']
        print(f"\n[NONE Target - Model says 'SQL is correct']")
        print(f"  Total: {none['total']}")
        if none['total'] > 0:
            evaluated = none['correct'] + none['incorrect']
            if evaluated > 0:
                accuracy = none['correct'] / evaluated * 100
                print(f"  Evaluated: {evaluated}")
                print(f"  Actually correct: {none['correct']} ({accuracy:.1f}%)")
                print(f"  Actually WRONG (FALSE POSITIVES): {none['incorrect']} ({100-accuracy:.1f}%)")
            if none['not_evaluated'] > 0:
                print(f"  Not evaluated: {none['not_evaluated']}")

        # Mutation target analysis
        mut = stats['mutation_target']
        print(f"\n[Mutation Target - Model suggests fixes]")
        print(f"  Total: {mut['total']}")
        if mut['total'] > 0:
            evaluated = mut['correct'] + mut['incorrect']
            if evaluated > 0:
                print(f"  Actually correct (unnecessary): {mut['correct']} ({mut['correct']/evaluated*100:.1f}%)")
                print(f"  Actually wrong (correct to mutate): {mut['incorrect']} ({mut['incorrect']/evaluated*100:.1f}%)")

            print(f"\n  By target:")
            for target, data in sorted(mut['by_target'].items()):
                total = data['total']
                correct = data['correct']
                incorrect = data['incorrect']
                if total > 0:
                    acc = incorrect / total * 100 if total > 0 else 0  # % actually needing fix
                    print(f"    {target:12}: {total:5} candidates, {incorrect:4} wrong ({acc:.0f}% correct to mutate)")

        # Confidence distribution
        print(f"\n[Confidence vs Correctness]")
        print(f"  {'Conf':>4} | {'Total':>6} | {'Correct':>7} | {'Wrong':>6} | {'Accuracy':>8}")
        print(f"  {'-'*4}-+-{'-'*6}-+-{'-'*7}-+-{'-'*6}-+-{'-'*8}")
        for conf in sorted(stats['confidence_distribution'].keys()):
            data = stats['confidence_distribution'][conf]
            total = data['total']
            correct = data['correct']
            incorrect = data['incorrect']
            evaluated = correct + incorrect
            acc = correct / evaluated * 100 if evaluated > 0 else 0
            print(f"  {conf:>4} | {total:>6} | {correct:>7} | {incorrect:>6} | {acc:>7.1f}%")

        # False positives
        if stats['false_positives']:
            print(f"\n[Sample False Positives - High Confidence NONE but Wrong]")
            for i, fp in enumerate(stats['false_positives'][:5]):
                print(f"\n  --- #{i+1} (prob_idx={fp['prob_idx']}, conf={fp['confidence']}) ---")
                print(f"  Scores: {fp['verifier_scores']}")
                print(f"  Issues: {fp['issues'][:100]}..." if fp['issues'] else "  Issues: None reported")
                print(f"  Q: {fp['question'][:100]}...")
                print(f"  Pred: {fp['pred_sql'][:100]}...")
                print(f"  Gold: {fp['gold_sql'][:100]}...")

        # Summary
        print(f"\n{'='*70}")
        print("[Summary]")
        none_fp = none['incorrect']
        none_total_eval = none['correct'] + none['incorrect']
        if none_total_eval > 0:
            fp_rate = none_fp / none_total_eval * 100
            print(f"  NONE false positive rate: {fp_rate:.1f}% ({none_fp}/{none_total_eval})")
            print(f"  -> These are cases where model gave high confidence but SQL was wrong")
        print(f"{'='*70}\n")

    def save_report(self, stats: Dict, output_path: str = None):
        """Save analysis to JSON file."""
        if output_path is None:
            os.makedirs(self.log_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(self.log_dir, f"checkpoint_analysis_{timestamp}.json")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False, default=str)
        print(f"Analysis saved to: {output_path}")
        return output_path


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Analyze checkpoint for verifier performance')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--output', type=str, default=None, help='Output JSON file')
    parser.add_argument('--no-eval', action='store_true', help='Skip ground truth evaluation')
    parser.add_argument('--timeout', type=int, default=30, help='SQL execution timeout')
    args = parser.parse_args()

    analyzer = CheckpointAnalyzer(eval_timeout=args.timeout)
    stats = analyzer.analyze(
        args.checkpoint,
        evaluate_correctness=not args.no_eval,
    )
    analyzer.print_report(stats)

    if args.output:
        analyzer.save_report(stats, args.output)
    else:
        analyzer.save_report(stats)


if __name__ == '__main__':
    main()
