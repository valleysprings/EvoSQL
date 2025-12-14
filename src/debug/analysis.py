#!/usr/bin/env python3
"""
Checkpoint Analysis Tools for SQL Self-Evolve.

This module provides tools for analyzing checkpoint data:
1. CrossCompareAnalyzer: Compare false positives across models/methods
2. SQLComplexityAnalyzer: Analyze SQL complexity using sqlglot

Usage:
    # Cross-model comparison
    python -m debug.analysis compare \
        --base-dir eval_tmp/inference/full/v3 \
        --dataset bird \
        --methods origin dapo drgrpo grpo

    # SQL complexity analysis
    python -m debug.analysis complexity \
        --checkpoint eval_tmp/inference/full/v3/qwen3-4b/origin/bird/M1/checkpoints/iter_0.pkl
"""

import pickle
import json
import os
import sys
import hashlib
from collections import defaultdict, Counter
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path

try:
    import sqlglot
    from sqlglot import exp
    SQLGLOT_AVAILABLE = True
except ImportError:
    SQLGLOT_AVAILABLE = False

# Global eval cache
_eval_cache = {}


def _eval_sql_cached(pred_sql: str, gold_sql: str, db_path: str, timeout: int = 30) -> str:
    """Evaluate SQL with caching."""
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
            kwargs={'plug_value': False, 'keep_distinct': False, 'progress_bar_for_each_datapoint': False}
        )
        _eval_cache[cache_key] = result
        return result
    except Exception as e:
        result = f'Error: {str(e)[:30]}'
        _eval_cache[cache_key] = result
        return result


# ==============================================================================
# SQL Complexity Analyzer
# ==============================================================================

def analyze_sql_complexity(sql: str) -> Dict[str, Any]:
    """Analyze SQL complexity using sqlglot."""
    if not SQLGLOT_AVAILABLE:
        return {'error': 'sqlglot not installed'}

    if not sql or not sql.strip():
        return {'error': 'empty_sql'}

    sql_clean = sql.strip()
    if sql_clean.startswith('--'):
        lines = sql_clean.split('\n')
        sql_clean = '\n'.join(l for l in lines if not l.strip().startswith('--'))
    if sql_clean.startswith('/*'):
        end = sql_clean.find('*/')
        if end > 0:
            sql_clean = sql_clean[end+2:].strip()

    try:
        parsed = sqlglot.parse_one(sql_clean, error_level=sqlglot.ErrorLevel.IGNORE)
    except Exception as e:
        return {'error': f'parse_error: {str(e)[:50]}'}

    if parsed is None:
        return {'error': 'parse_failed'}

    metrics = {
        'tables': [], 'num_tables': 0,
        'joins': [], 'num_joins': 0, 'join_types': [],
        'aggregations': [], 'num_aggregations': 0,
        'where_conditions': 0, 'having_conditions': 0,
        'group_by_cols': 0, 'order_by_cols': 0,
        'subqueries': 0, 'distinct': False, 'limit': False, 'union': False,
    }

    for table in parsed.find_all(exp.Table):
        if table.name:
            metrics['tables'].append(table.name)
    metrics['num_tables'] = len(set(metrics['tables']))

    for join in parsed.find_all(exp.Join):
        join_type = 'INNER'
        if join.args.get('kind'):
            join_type = join.args['kind'].upper()
        elif join.args.get('side'):
            join_type = f"{join.args['side'].upper()} JOIN"
        metrics['joins'].append(join_type)
        metrics['join_types'].append(join_type)
    metrics['num_joins'] = len(metrics['joins'])

    agg_types = (exp.Count, exp.Sum, exp.Avg, exp.Max, exp.Min)
    for agg in parsed.find_all(agg_types):
        metrics['aggregations'].append(type(agg).__name__.upper())
    metrics['num_aggregations'] = len(metrics['aggregations'])

    for where in parsed.find_all(exp.Where):
        metrics['where_conditions'] = 1 + len(list(where.find_all(exp.And))) + len(list(where.find_all(exp.Or)))

    for having in parsed.find_all(exp.Having):
        metrics['having_conditions'] = 1 + len(list(having.find_all(exp.And))) + len(list(having.find_all(exp.Or)))

    for group in parsed.find_all(exp.Group):
        metrics['group_by_cols'] = len(list(group.find_all(exp.Column)))

    for order in parsed.find_all(exp.Order):
        metrics['order_by_cols'] = len(list(order.find_all(exp.Ordered)))

    metrics['subqueries'] = len(list(parsed.find_all(exp.Subquery)))
    metrics['distinct'] = len(list(parsed.find_all(exp.Distinct))) > 0
    metrics['limit'] = parsed.find(exp.Limit) is not None
    metrics['union'] = len(list(parsed.find_all(exp.Union))) > 0

    return metrics


def compare_complexity(gold_metrics: Dict, pred_metrics: Dict) -> Dict[str, Any]:
    """Compare gold and pred SQL complexity."""
    if 'error' in gold_metrics or 'error' in pred_metrics:
        return {'gold_error': gold_metrics.get('error'), 'pred_error': pred_metrics.get('error')}

    return {
        'table_diff': pred_metrics['num_tables'] - gold_metrics['num_tables'],
        'join_diff': pred_metrics['num_joins'] - gold_metrics['num_joins'],
        'agg_diff': pred_metrics['num_aggregations'] - gold_metrics['num_aggregations'],
        'missing_join': gold_metrics['num_joins'] > 0 and pred_metrics['num_joins'] == 0,
        'extra_join': gold_metrics['num_joins'] == 0 and pred_metrics['num_joins'] > 0,
        'agg_type_mismatch': set(gold_metrics['aggregations']) != set(pred_metrics['aggregations']),
        'missing_where': gold_metrics['where_conditions'] > 0 and pred_metrics['where_conditions'] == 0,
        'missing_group_by': gold_metrics['group_by_cols'] > 0 and pred_metrics['group_by_cols'] == 0,
    }


# ==============================================================================
# Cross Compare Analyzer
# ==============================================================================

class CrossCompareAnalyzer:
    """Compare verifier false positives across models, methods, and algorithms."""

    def __init__(self, base_dir: str = 'eval_tmp/inference', eval_timeout: int = 30):
        self.base_dir = base_dir
        self.eval_timeout = eval_timeout
        self._checkpoint_cache = {}

    def discover_checkpoints(
        self,
        dataset: str = 'bird',
        models: List[str] = None,
        methods: List[str] = None,
        iteration: int = 0,
        M: int = 1,
    ) -> Dict[str, str]:
        """Discover all available checkpoints for a dataset."""
        checkpoints = {}
        base = Path(self.base_dir)

        if not base.exists():
            return checkpoints

        for model_dir in base.iterdir():
            if not model_dir.is_dir():
                continue
            model = model_dir.name
            if models and model not in models:
                continue

            for method_dir in model_dir.iterdir():
                if not method_dir.is_dir():
                    continue
                method = method_dir.name
                if methods and method not in methods:
                    continue

                dataset_dir = method_dir / dataset
                if not dataset_dir.exists():
                    continue

                m_dir = dataset_dir / f'M{M}'
                if not m_dir.exists():
                    # Try without M directory (sharded structure)
                    ckpt_path = dataset_dir / 'checkpoints' / f'iter_{iteration}.pkl'
                    if ckpt_path.exists():
                        config_name = f"{model}/{method}"
                        checkpoints[config_name] = str(ckpt_path)
                    continue

                ckpt_path = m_dir / 'checkpoints' / f'iter_{iteration}.pkl'
                if ckpt_path.exists():
                    config_name = f"{model}/{method}"
                    checkpoints[config_name] = str(ckpt_path)

        return checkpoints

    def load_checkpoint(self, path: str) -> List[Dict]:
        """Load checkpoint with caching."""
        if path in self._checkpoint_cache:
            return self._checkpoint_cache[path]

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
        top_k: int = 1,
    ) -> Dict:
        """Analyze a single checkpoint for false positives."""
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

            sorted_cands = sorted(candidates, key=lambda x: x.get('confidence', 0), reverse=True)
            top_cands = sorted_cands[:top_k]

            for cand in top_cands:
                confidence = cand.get('confidence', 0)
                next_target = cand.get('next_target')
                pred_sql = cand.get('sql', '')

                if next_target == 'NONE' and confidence >= confidence_threshold:
                    is_correct = None
                    if evaluate_correctness and pred_sql and gold_sql and db_path:
                        exec_result = _eval_sql_cached(pred_sql, gold_sql, db_path, self.eval_timeout)
                        is_correct = exec_result == 'Match'

                    if is_correct is False:
                        result['false_positive_indices'].add(prob_idx)
                    elif is_correct is True:
                        result['high_conf_correct_indices'].add(prob_idx)

            result['per_problem'][prob_idx] = {
                'question': problem.get('question', problem.get('orig_prompt', ''))[:200],
                'gold_sql': gold_sql[:200],
            }

        return result

    def cross_compare(
        self,
        checkpoints: Dict[str, str],
        confidence_threshold: float = 8.0,
        evaluate_correctness: bool = True,
        top_k: int = 1,
    ) -> Dict:
        """Compare false positives across multiple checkpoints."""
        print(f"Analyzing {len(checkpoints)} checkpoints (top-{top_k} per problem)...")

        analyses = {}
        for i, (config_name, ckpt_path) in enumerate(checkpoints.items()):
            print(f"  [{i+1}/{len(checkpoints)}] Analyzing {config_name}...")
            analyses[config_name] = self.analyze_single_checkpoint(
                ckpt_path, confidence_threshold, evaluate_correctness, top_k
            )

        report = {
            'timestamp': datetime.now().isoformat(),
            'num_checkpoints': len(checkpoints),
            'configs': list(checkpoints.keys()),
            'confidence_threshold': confidence_threshold,
            'per_config_stats': {},
            'always_fp': [],
            'sometimes_fp': {},
        }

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

        num_problems = analyses[list(checkpoints.keys())[0]]['num_problems']
        for prob_idx in range(num_problems):
            fp_configs = [c for c, a in analyses.items() if prob_idx in a['false_positive_indices']]
            if len(fp_configs) == len(checkpoints):
                report['always_fp'].append(prob_idx)
            elif fp_configs:
                report['sometimes_fp'][prob_idx] = fp_configs

        return report

    def print_report(self, report: Dict):
        """Print comparison report."""
        print("\n" + "=" * 80)
        print("CROSS-MODEL/METHOD FALSE POSITIVE COMPARISON")
        print("=" * 80)

        print(f"\n[Per-Config Statistics]")
        print(f"  {'Config':<30} | {'FP':>4} | {'Correct':>7} | {'FP Rate':>8}")
        print(f"  {'-'*30}-+-{'-'*4}-+-{'-'*7}-+-{'-'*8}")

        for config, stats in sorted(report['per_config_stats'].items()):
            fp = stats['false_positives']
            correct = stats['high_conf_correct']
            rate = stats['fp_rate'] * 100
            print(f"  {config:<30} | {fp:>4} | {correct:>7} | {rate:>7.1f}%")

        print(f"\n[Problem Categories]")
        print(f"  Always FP (hard problems): {len(report['always_fp'])}")
        print(f"  Sometimes FP: {len(report['sometimes_fp'])}")
        print("=" * 80)

    def save_report(self, report: Dict, output_path: str = None):
        """Save report to JSON."""
        if output_path is None:
            os.makedirs('logs/analysis', exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f'logs/analysis/cross_compare_{timestamp}.json'

        report_json = json.loads(json.dumps(report, default=lambda x: list(x) if isinstance(x, set) else str(x)))

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report_json, f, indent=2, ensure_ascii=False)

        print(f"\nReport saved to: {output_path}")
        return output_path


# ==============================================================================
# CLI
# ==============================================================================

def cmd_compare(args):
    """Cross-compare checkpoints."""
    analyzer = CrossCompareAnalyzer(base_dir=args.base_dir)

    checkpoints = analyzer.discover_checkpoints(
        dataset=args.dataset,
        models=args.models,
        methods=args.methods,
        iteration=args.iteration,
        M=args.M,
    )

    if not checkpoints:
        print(f"No checkpoints found in {args.base_dir} for dataset={args.dataset}")
        return

    print(f"Found {len(checkpoints)} checkpoints:")
    for name in sorted(checkpoints.keys()):
        print(f"  - {name}")

    report = analyzer.cross_compare(
        checkpoints,
        confidence_threshold=args.confidence,
        evaluate_correctness=not args.no_eval,
        top_k=args.top_k,
    )

    analyzer.print_report(report)

    if args.output:
        analyzer.save_report(report, args.output)
    else:
        analyzer.save_report(report)


def cmd_complexity(args):
    """Analyze SQL complexity from checkpoint."""
    if not SQLGLOT_AVAILABLE:
        print("Error: sqlglot not installed. Run: pip install sqlglot")
        return

    self_evolve_dir = os.path.join(os.path.dirname(__file__), '..', 'self-evolve')
    if self_evolve_dir not in sys.path:
        sys.path.insert(0, self_evolve_dir)

    with open(args.checkpoint, 'rb') as f:
        problems = pickle.load(f)

    print(f"Loaded {len(problems)} problems from {args.checkpoint}")

    stats = {'total': 0, 'patterns': Counter()}

    for prob_idx, problem in enumerate(problems[:args.limit] if args.limit else problems):
        gold_sql = problem.get('gold_sql', '')
        gold_metrics = analyze_sql_complexity(gold_sql)

        pool = problem.get('pool')
        if not pool:
            continue

        candidates = pool.candidates if hasattr(pool, 'candidates') else []
        for cand in candidates[:1]:  # Top candidate
            pred_sql = cand.get('sql', '')
            pred_metrics = analyze_sql_complexity(pred_sql)
            diff = compare_complexity(gold_metrics, pred_metrics)

            for key in ['missing_join', 'extra_join', 'agg_type_mismatch', 'missing_where', 'missing_group_by']:
                if diff.get(key):
                    stats['patterns'][key] += 1

            stats['total'] += 1

    print(f"\n[Complexity Patterns] (from {stats['total']} samples)")
    for pattern, count in stats['patterns'].most_common():
        print(f"  {pattern}: {count}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Checkpoint Analysis Tools')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Cross-compare checkpoints')
    compare_parser.add_argument('--base-dir', type=str, default='eval_tmp/inference/full/v3',
                               help='Base directory for checkpoints')
    compare_parser.add_argument('--dataset', type=str, default='bird', help='Dataset (bird/spider)')
    compare_parser.add_argument('--models', nargs='+', default=None, help='Filter by models')
    compare_parser.add_argument('--methods', nargs='+', default=None, help='Filter by methods (origin/dapo/drgrpo/grpo)')
    compare_parser.add_argument('--iteration', type=int, default=0, help='Iteration to analyze')
    compare_parser.add_argument('--M', type=int, default=1, help='M value')
    compare_parser.add_argument('--confidence', type=float, default=8.0, help='Confidence threshold')
    compare_parser.add_argument('--top-k', type=int, default=1, help='Top-k candidates to check')
    compare_parser.add_argument('--no-eval', action='store_true', help='Skip SQL evaluation')
    compare_parser.add_argument('--output', type=str, help='Output JSON file')

    # Complexity command
    complexity_parser = subparsers.add_parser('complexity', help='Analyze SQL complexity')
    complexity_parser.add_argument('--checkpoint', type=str, required=True, help='Checkpoint file')
    complexity_parser.add_argument('--limit', type=int, default=None, help='Limit problems to analyze')

    args = parser.parse_args()

    if args.command == 'compare':
        cmd_compare(args)
    elif args.command == 'complexity':
        cmd_complexity(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
