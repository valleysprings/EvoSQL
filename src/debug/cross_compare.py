#!/usr/bin/env python3
"""
Cross-model/method checkpoint comparison analyzer.

Compare false positives (high confidence but wrong) across:
- Different models (qwen3-4b, qwen3b, qwen7b, qwen3-30b)
- Different training methods (origin, dapo, drgrpo, grpo)
- Different algorithms (v1, v2, v3, v3-overgen, etc.)

Usage:
    python -m debug.cross_compare --base-dir eval_tmp/inference/limit200 --dataset bird

    # Compare specific configs
    python -m debug.cross_compare \
        --checkpoints v3/qwen3-30b/origin/bird v3/qwen3-30b/dapo/bird \
        --base-dir eval_tmp/inference/limit200

    # Output detailed report
    python -m debug.cross_compare --base-dir eval_tmp/inference/limit200 --dataset bird --output report.json

    # Fast mode: only check top-1 candidate per problem
    python -m debug.cross_compare --base-dir eval_tmp/inference/limit200 --dataset bird --top-k 1
"""

import pickle
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib


# Global eval cache to avoid re-evaluating same SQL
_eval_cache = {}


def _eval_sql_cached(pred_sql: str, gold_sql: str, db_path: str, timeout: int = 30) -> str:
    """Evaluate SQL with caching."""
    # Create cache key
    cache_key = hashlib.md5(f"{pred_sql}|{gold_sql}|{db_path}".encode()).hexdigest()

    if cache_key in _eval_cache:
        return _eval_cache[cache_key]

    try:
        from func_timeout import func_timeout, FunctionTimedOut
        rewards_dir = os.path.join(os.path.dirname(__file__), '..', 'rewards')
        if rewards_dir not in sys.path:
            sys.path.insert(0, rewards_dir)
        from exec_eval import eval_exec_match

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
        _eval_cache[cache_key] = result
        return result
    except FunctionTimedOut:
        result = 'Timeout'
        _eval_cache[cache_key] = result
        return result
    except Exception as e:
        result = f'Error: {str(e)[:30]}'
        _eval_cache[cache_key] = result
        return result


class CrossCompareAnalyzer:
    """
    Compare verifier false positives across models, methods, and algorithms.

    Key analyses:
    1. Which problems are consistently wrong across all configs (hard problems)
    2. Which problems are wrong only for specific models/methods (model-specific issues)
    3. False positive rate comparison across configs
    4. Confidence calibration comparison
    """

    def __init__(
        self,
        base_dir: str = 'eval_tmp/inference',
        eval_timeout: int = 30,
    ):
        self.base_dir = base_dir
        self.eval_timeout = eval_timeout

        # Cache for loaded checkpoints
        self._checkpoint_cache = {}

    def discover_checkpoints(
        self,
        dataset: str = 'bird',
        iteration: int = 0,
        M: int = 1,
    ) -> Dict[str, str]:
        """
        Discover all available checkpoints for a dataset.

        Returns:
            Dict mapping config_name to checkpoint_path
            e.g., {'v3/qwen3-30b/origin': 'path/to/iter_0.pkl'}
        """
        checkpoints = {}
        base = Path(self.base_dir)

        # Pattern: {method}/{model}/{training}/{dataset}/M{M}/checkpoints/iter_{iteration}.pkl
        for method_dir in base.iterdir():
            if not method_dir.is_dir():
                continue
            method = method_dir.name

            for model_dir in method_dir.iterdir():
                if not model_dir.is_dir():
                    continue
                model = model_dir.name

                for training_dir in model_dir.iterdir():
                    if not training_dir.is_dir():
                        continue
                    training = training_dir.name

                    # Check for dataset directory
                    dataset_dir = training_dir / dataset
                    if not dataset_dir.exists():
                        continue

                    # Check for M directory
                    m_dir = dataset_dir / f'M{M}'
                    if not m_dir.exists():
                        continue

                    # Check for checkpoint
                    ckpt_path = m_dir / 'checkpoints' / f'iter_{iteration}.pkl'
                    if ckpt_path.exists():
                        config_name = f"{method}/{model}/{training}"
                        checkpoints[config_name] = str(ckpt_path)

        return checkpoints

    def load_checkpoint(self, path: str) -> List[Dict]:
        """Load checkpoint with caching."""
        if path in self._checkpoint_cache:
            return self._checkpoint_cache[path]

        # Add paths for unpickling
        self_evolve_dir = os.path.join(os.path.dirname(__file__), '..', 'self-evolve')
        if self_evolve_dir not in sys.path:
            sys.path.insert(0, self_evolve_dir)

        with open(path, 'rb') as f:
            data = pickle.load(f)

        self._checkpoint_cache[path] = data
        return data

    def analyze_single_checkpoint(
        self,
        checkpoint_path: str,
        confidence_threshold: float = 8.0,
        evaluate_correctness: bool = True,
        top_k: int = 1,  # Only check top-k candidates per problem for speed
    ) -> Dict:
        """
        Analyze a single checkpoint for false positives.

        Args:
            checkpoint_path: Path to checkpoint
            confidence_threshold: Threshold for high confidence
            evaluate_correctness: Whether to evaluate SQL
            top_k: Only check top-k candidates per problem (1 = fastest)

        Returns dict with:
        - false_positive_indices: set of problem indices with high-conf NONE but wrong
        - per_problem_stats: dict of problem_idx -> stats
        """
        problems = self.load_checkpoint(checkpoint_path)

        result = {
            'path': checkpoint_path,
            'num_problems': len(problems),
            'false_positive_indices': set(),
            'high_conf_correct_indices': set(),
            'per_problem': {},
        }

        for prob_idx, problem in enumerate(problems):
            pool = problem.get('pool')
            if not pool:
                continue

            candidates = pool.candidates if hasattr(pool, 'candidates') else []
            gold_sql = problem.get('gold_sql', '')
            db_path = problem.get('db_path', '')

            # Sort by confidence and take top-k
            sorted_cands = sorted(candidates, key=lambda x: x.get('confidence', 0), reverse=True)
            top_cands = sorted_cands[:top_k]

            prob_stats = {
                'question': problem.get('question', problem.get('orig_prompt', ''))[:200],
                'gold_sql': gold_sql[:200],
                'high_conf_none_candidates': [],
                'best_confidence': top_cands[0].get('confidence', 0) if top_cands else 0,
                'best_is_correct': None,
            }

            for cand in top_cands:
                confidence = cand.get('confidence', 0)
                next_target = cand.get('next_target')
                pred_sql = cand.get('sql', '')

                # Check high-confidence NONE candidates
                if next_target == 'NONE' and confidence >= confidence_threshold:
                    # Evaluate correctness
                    is_correct = None
                    if evaluate_correctness and pred_sql and gold_sql and db_path:
                        exec_result = _eval_sql_cached(pred_sql, gold_sql, db_path, self.eval_timeout)
                        is_correct = exec_result == 'Match'

                    prob_stats['high_conf_none_candidates'].append({
                        'confidence': confidence,
                        'is_correct': is_correct,
                        'sql': pred_sql[:150],
                        'verifier_scores': cand.get('verifier_scores', {}),
                    })

                    if is_correct is False:
                        result['false_positive_indices'].add(prob_idx)
                    elif is_correct is True:
                        result['high_conf_correct_indices'].add(prob_idx)

            result['per_problem'][prob_idx] = prob_stats

        return result

    def cross_compare(
        self,
        checkpoints: Dict[str, str],
        confidence_threshold: float = 8.0,
        evaluate_correctness: bool = True,
        top_k: int = 1,
    ) -> Dict:
        """
        Compare false positives across multiple checkpoints.

        Args:
            checkpoints: Dict mapping config_name to checkpoint_path
            top_k: Only check top-k candidates per problem

        Returns:
            Comprehensive comparison report
        """
        print(f"Analyzing {len(checkpoints)} checkpoints (top-{top_k} per problem)...")

        # Analyze each checkpoint
        analyses = {}
        for i, (config_name, ckpt_path) in enumerate(checkpoints.items()):
            print(f"  [{i+1}/{len(checkpoints)}] Analyzing {config_name}...")
            analyses[config_name] = self.analyze_single_checkpoint(
                ckpt_path,
                confidence_threshold=confidence_threshold,
                evaluate_correctness=evaluate_correctness,
                top_k=top_k,
            )

        # Cross-compare false positives
        all_fp_indices = set()
        for analysis in analyses.values():
            all_fp_indices.update(analysis['false_positive_indices'])

        # Categorize problems
        report = {
            'timestamp': datetime.now().isoformat(),
            'num_checkpoints': len(checkpoints),
            'configs': list(checkpoints.keys()),
            'confidence_threshold': confidence_threshold,
            'top_k': top_k,

            # Summary stats per config
            'per_config_stats': {},

            # Problem categories
            'always_fp': [],      # FP in ALL configs
            'never_fp': [],       # Not FP in any config
            'sometimes_fp': {},   # FP in some configs - maps prob_idx to list of failing configs

            # Detailed problem analysis
            'problem_details': {},
        }

        # Per-config stats
        for config_name, analysis in analyses.items():
            fp_count = len(analysis['false_positive_indices'])
            correct_count = len(analysis['high_conf_correct_indices'])
            total_high_conf = fp_count + correct_count

            report['per_config_stats'][config_name] = {
                'num_problems': analysis['num_problems'],
                'false_positives': fp_count,
                'high_conf_correct': correct_count,
                'fp_rate': fp_count / total_high_conf if total_high_conf > 0 else 0,
            }

        # Categorize each problem
        num_problems = analyses[list(checkpoints.keys())[0]]['num_problems']

        for prob_idx in range(num_problems):
            fp_configs = []
            correct_configs = []

            for config_name, analysis in analyses.items():
                if prob_idx in analysis['false_positive_indices']:
                    fp_configs.append(config_name)
                elif prob_idx in analysis['high_conf_correct_indices']:
                    correct_configs.append(config_name)

            if len(fp_configs) == len(checkpoints):
                # FP in ALL configs - hard problem
                report['always_fp'].append(prob_idx)
            elif len(fp_configs) == 0:
                # Never FP
                report['never_fp'].append(prob_idx)
            elif len(fp_configs) > 0:
                # FP in some configs
                report['sometimes_fp'][prob_idx] = fp_configs

            # Store details for problems with FPs
            if fp_configs:
                # Get problem details from first config
                first_config = list(checkpoints.keys())[0]
                prob_stats = analyses[first_config]['per_problem'].get(prob_idx, {})

                report['problem_details'][prob_idx] = {
                    'question': prob_stats.get('question', ''),
                    'gold_sql': prob_stats.get('gold_sql', ''),
                    'fp_in_configs': fp_configs,
                    'correct_in_configs': correct_configs,
                    'num_fp_configs': len(fp_configs),
                    'num_correct_configs': len(correct_configs),
                }

        return report

    def print_report(self, report: Dict):
        """Print comparison report."""
        print("\n" + "=" * 80)
        print("CROSS-MODEL/METHOD FALSE POSITIVE COMPARISON")
        print("=" * 80)

        print(f"\n[Configuration]")
        print(f"  Checkpoints analyzed: {report['num_checkpoints']}")
        print(f"  Confidence threshold: {report['confidence_threshold']}")
        print(f"  Top-K candidates checked: {report.get('top_k', 'all')}")

        print(f"\n[Per-Config Statistics]")
        print(f"  {'Config':<40} | {'FP':>4} | {'Correct':>7} | {'FP Rate':>8}")
        print(f"  {'-'*40}-+-{'-'*4}-+-{'-'*7}-+-{'-'*8}")

        for config, stats in sorted(report['per_config_stats'].items()):
            fp = stats['false_positives']
            correct = stats['high_conf_correct']
            rate = stats['fp_rate'] * 100
            print(f"  {config:<40} | {fp:>4} | {correct:>7} | {rate:>7.1f}%")

        print(f"\n[Problem Categories]")
        print(f"  Always FP (hard problems): {len(report['always_fp'])}")
        print(f"  Sometimes FP: {len(report['sometimes_fp'])}")
        print(f"  Never FP: {len(report['never_fp'])}")

        # Show always-FP problems (hardest)
        if report['always_fp']:
            print(f"\n[Always False Positive Problems - Failed in ALL configs]")
            for i, prob_idx in enumerate(report['always_fp'][:10]):
                details = report['problem_details'].get(prob_idx, {})
                print(f"\n  Problem {prob_idx}:")
                print(f"    Q: {details.get('question', 'N/A')[:100]}...")
                print(f"    Gold: {details.get('gold_sql', 'N/A')[:80]}...")

        # Show sometimes-FP problems grouped by which configs fail
        if report['sometimes_fp']:
            print(f"\n[Sometimes False Positive - Model/Method Specific Issues]")

            # Group by failing config pattern
            pattern_groups = defaultdict(list)
            for prob_idx, failing_configs in report['sometimes_fp'].items():
                pattern = tuple(sorted(failing_configs))
                pattern_groups[pattern].append(prob_idx)

            # Sort by frequency
            for pattern, prob_indices in sorted(pattern_groups.items(), key=lambda x: -len(x[1]))[:10]:
                print(f"\n  Fails in: {', '.join(pattern)}")
                print(f"  Count: {len(prob_indices)} problems")
                # Show first example
                if prob_indices:
                    prob_idx = prob_indices[0]
                    details = report['problem_details'].get(prob_idx, {})
                    print(f"    Example (prob {prob_idx}): {details.get('question', 'N/A')[:80]}...")

        print(f"\n{'='*80}")

    def save_report(self, report: Dict, output_path: str = None):
        """Save report to JSON."""
        if output_path is None:
            os.makedirs('logs/debug', exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f'logs/debug/cross_compare_{timestamp}.json'

        # Convert sets to lists for JSON serialization
        report_json = json.loads(json.dumps(report, default=lambda x: list(x) if isinstance(x, set) else str(x)))

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report_json, f, indent=2, ensure_ascii=False)

        print(f"\nReport saved to: {output_path}")
        return output_path

    def generate_diff_report(
        self,
        report: Dict,
        focus_configs: List[str] = None,
    ) -> str:
        """
        Generate a diff-style report showing what differs between configs.

        Useful for understanding:
        - What does model A get wrong that model B gets right?
        - What problems are specific to a training method?
        """
        lines = []
        lines.append("=" * 80)
        lines.append("DIFFERENTIAL ANALYSIS")
        lines.append("=" * 80)

        configs = focus_configs or report['configs']

        if len(configs) < 2:
            return "Need at least 2 configs for diff analysis"

        # Pairwise comparison
        for i, config_a in enumerate(configs):
            for config_b in configs[i+1:]:
                lines.append(f"\n[{config_a} vs {config_b}]")

                # Find problems that differ
                only_a_fails = []
                only_b_fails = []

                for prob_idx, failing_configs in report['sometimes_fp'].items():
                    a_fails = config_a in failing_configs
                    b_fails = config_b in failing_configs

                    if a_fails and not b_fails:
                        only_a_fails.append(prob_idx)
                    elif b_fails and not a_fails:
                        only_b_fails.append(prob_idx)

                lines.append(f"  Only {config_a} fails: {len(only_a_fails)} problems")
                lines.append(f"  Only {config_b} fails: {len(only_b_fails)} problems")

                # Show examples
                if only_a_fails:
                    lines.append(f"\n  Examples where only {config_a} fails:")
                    for prob_idx in only_a_fails[:3]:
                        details = report['problem_details'].get(prob_idx, {})
                        lines.append(f"    - Prob {prob_idx}: {details.get('question', 'N/A')[:60]}...")

                if only_b_fails:
                    lines.append(f"\n  Examples where only {config_b} fails:")
                    for prob_idx in only_b_fails[:3]:
                        details = report['problem_details'].get(prob_idx, {})
                        lines.append(f"    - Prob {prob_idx}: {details.get('question', 'N/A')[:60]}...")

        return "\n".join(lines)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Cross-model/method checkpoint comparison')
    parser.add_argument('--base-dir', type=str, default='eval_tmp/inference/limit200',
                       help='Base directory for checkpoints')
    parser.add_argument('--dataset', type=str, default='bird',
                       help='Dataset to analyze')
    parser.add_argument('--iteration', type=int, default=0,
                       help='Iteration to analyze (0 = after first round)')
    parser.add_argument('--M', type=int, default=1,
                       help='M value to analyze')
    parser.add_argument('--checkpoints', nargs='+', default=None,
                       help='Specific checkpoint configs (e.g., v3/qwen3-30b/origin)')
    parser.add_argument('--confidence', type=float, default=8.0,
                       help='Confidence threshold for false positive detection')
    parser.add_argument('--top-k', type=int, default=1,
                       help='Only check top-k candidates per problem (1 = fastest)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file')
    parser.add_argument('--no-eval', action='store_true',
                       help='Skip SQL evaluation (faster but less accurate)')
    parser.add_argument('--diff', action='store_true',
                       help='Generate differential analysis')
    parser.add_argument('--filter-method', type=str, default=None,
                       help='Only include configs with this method (e.g., v3)')
    parser.add_argument('--filter-model', type=str, default=None,
                       help='Only include configs with this model (e.g., qwen3-30b)')
    parser.add_argument('--filter-training', type=str, default=None,
                       help='Only include configs with this training (e.g., origin)')
    args = parser.parse_args()

    analyzer = CrossCompareAnalyzer(base_dir=args.base_dir)

    # Discover or use specified checkpoints
    if args.checkpoints:
        checkpoints = {}
        for config in args.checkpoints:
            # Construct full path
            full_path = os.path.join(args.base_dir, config, args.dataset, f'M{args.M}', 'checkpoints', f'iter_{args.iteration}.pkl')
            if os.path.exists(full_path):
                checkpoints[config] = full_path
            else:
                print(f"Warning: Checkpoint not found: {full_path}")
    else:
        print(f"Discovering checkpoints in {args.base_dir} for {args.dataset}...")
        checkpoints = analyzer.discover_checkpoints(
            dataset=args.dataset,
            iteration=args.iteration,
            M=args.M,
        )

        # Apply filters
        if args.filter_method or args.filter_model or args.filter_training:
            filtered = {}
            for config, path in checkpoints.items():
                parts = config.split('/')
                method, model, training = parts[0], parts[1], parts[2]

                if args.filter_method and args.filter_method not in method:
                    continue
                if args.filter_model and args.filter_model not in model:
                    continue
                if args.filter_training and args.filter_training != training:
                    continue

                filtered[config] = path
            checkpoints = filtered

    if not checkpoints:
        print("No checkpoints found!")
        return

    print(f"Found {len(checkpoints)} checkpoints:")
    for name in sorted(checkpoints.keys())[:20]:
        print(f"  - {name}")
    if len(checkpoints) > 20:
        print(f"  ... and {len(checkpoints) - 20} more")

    # Run comparison
    report = analyzer.cross_compare(
        checkpoints,
        confidence_threshold=args.confidence,
        evaluate_correctness=not args.no_eval,
        top_k=args.top_k,
    )

    # Print report
    analyzer.print_report(report)

    # Generate diff if requested
    if args.diff:
        diff_report = analyzer.generate_diff_report(report)
        print(diff_report)

    # Save report
    if args.output:
        analyzer.save_report(report, args.output)
    else:
        analyzer.save_report(report)


if __name__ == '__main__':
    main()
