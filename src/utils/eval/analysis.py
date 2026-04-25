#!/usr/bin/env python3
"""
Analysis Tools for TTS² (Test-Time Scaling Text2SQL).

This module provides tools for analyzing experimental results:
1. MethodComparisonAnalyzer: Compare self-evolve vs co-evolve methods across datasets
2. ConfidenceAnalyzer: Analyze confidence scoring and softmax selection issues
3. CrossCompareAnalyzer: Compare false positives across models/methods

Usage:
    # Compare self-evolve vs co-evolve methods
    python -m src.utils.eval.analysis compare-methods \
        --base-dir eval_tmp/inference/limit200 \
        --output table

    # Analyze confidence distribution
    python -m src.utils.eval.analysis confidence \
        --checkpoint eval_tmp/inference/limit200/co-evolve/qwen3-4b/origin/bird/M1/checkpoints/iter_0.pkl
"""

import pickle
import json
import os
import csv
import glob
from collections import defaultdict, Counter
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path


# ==============================================================================
# Method Comparison Analyzer (Self-Evolve vs Co-Evolve)
# ==============================================================================

class MethodComparisonAnalyzer:
    """Compare self-evolve and co-evolve methods across datasets and models."""

    def __init__(self, base_dir: str = 'eval_tmp/inference/limit200'):
        self.base_dir = Path(base_dir)
        self.datasets = ['bird', 'spider-dev', 'spider-test']
        self.methods = ['self-evolve', 'co-evolve']

    def collect_greedy_results(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Collect greedy accuracy from all CSV files.

        Returns:
            {method: {model: {dataset: greedy_accuracy}}}
        """
        results = defaultdict(lambda: defaultdict(dict))

        for method in self.methods:
            pattern = str(self.base_dir / method / '*/origin/*/grid_search_results.csv')
            for csv_file in glob.glob(pattern):
                path = Path(csv_file)
                parts = path.parts
                model = parts[-4]  # e.g., 'qwen3-4b'
                dataset = parts[-2]  # e.g., 'bird'

                try:
                    with open(csv_file) as f:
                        reader = list(csv.DictReader(f))
                        if reader:
                            greedy = float(reader[0].get('greedy', 0))
                            results[method][model][dataset] = greedy
                except Exception as e:
                    print(f"Error reading {csv_file}: {e}")

        return results

    def generate_comparison_table(self, results: Dict = None) -> str:
        """Generate a markdown table comparing methods."""
        if results is None:
            results = self.collect_greedy_results()

        # Get all models
        all_models = set()
        for method in self.methods:
            all_models.update(results[method].keys())
        models = sorted(all_models)

        # Build table
        lines = []
        lines.append("=" * 100)
        lines.append("GREEDY ACCURACY COMPARISON: Self-Evolve vs Co-Evolve (limit=200)")
        lines.append("=" * 100)
        lines.append("")

        # Table 1: Iteration results
        lines.append("## Self-Evolve Method")
        lines.append("-" * 80)
        header = f"{'Model':<15} | {'BIRD':<10} | {'Spider-Dev':<12} | {'Spider-Test':<12} | {'Avg':<8}"
        lines.append(header)
        lines.append("-" * 80)

        iter_avgs = []
        for model in models:
            bird = results['self-evolve'].get(model, {}).get('bird', 0)
            sdev = results['self-evolve'].get(model, {}).get('spider-dev', 0)
            stest = results['self-evolve'].get(model, {}).get('spider-test', 0)
            avg = (bird + sdev + stest) / 3 if all([bird, sdev, stest]) else 0
            iter_avgs.append(avg)
            lines.append(f"{model:<15} | {bird:<10.4f} | {sdev:<12.4f} | {stest:<12.4f} | {avg:<8.4f}")
        lines.append("-" * 80)
        lines.append("")

        # Table 2: Lineage results
        lines.append("## Co-Evolve Method (Critic-guided)")
        lines.append("-" * 80)
        lines.append(header)
        lines.append("-" * 80)

        lineage_avgs = []
        for model in models:
            bird = results['co-evolve'].get(model, {}).get('bird', 0)
            sdev = results['co-evolve'].get(model, {}).get('spider-dev', 0)
            stest = results['co-evolve'].get(model, {}).get('spider-test', 0)
            avg = (bird + sdev + stest) / 3 if all([bird, sdev, stest]) else 0
            lineage_avgs.append(avg)
            lines.append(f"{model:<15} | {bird:<10.4f} | {sdev:<12.4f} | {stest:<12.4f} | {avg:<8.4f}")
        lines.append("-" * 80)
        lines.append("")

        # Table 3: Difference (Lineage - Iteration)
        lines.append("## Difference (Co-Evolve - Self-Evolve)")
        lines.append("-" * 80)
        lines.append(header)
        lines.append("-" * 80)

        for i, model in enumerate(models):
            bird_i = results['self-evolve'].get(model, {}).get('bird', 0)
            sdev_i = results['self-evolve'].get(model, {}).get('spider-dev', 0)
            stest_i = results['self-evolve'].get(model, {}).get('spider-test', 0)

            bird_l = results['co-evolve'].get(model, {}).get('bird', 0)
            sdev_l = results['co-evolve'].get(model, {}).get('spider-dev', 0)
            stest_l = results['co-evolve'].get(model, {}).get('spider-test', 0)

            d_bird = bird_l - bird_i
            d_sdev = sdev_l - sdev_i
            d_stest = stest_l - stest_i
            d_avg = lineage_avgs[i] - iter_avgs[i]

            # Color coding with + or -
            def fmt(v):
                if v > 0:
                    return f"+{v:.4f}"
                else:
                    return f"{v:.4f}"

            lines.append(f"{model:<15} | {fmt(d_bird):<10} | {fmt(d_sdev):<12} | {fmt(d_stest):<12} | {fmt(d_avg):<8}")

        lines.append("-" * 80)
        lines.append("")

        # Summary statistics
        lines.append("## Summary")
        lines.append("-" * 80)

        # Average across all models
        for dataset in self.datasets:
            iter_vals = [results['self-evolve'].get(m, {}).get(dataset, 0) for m in models if results['self-evolve'].get(m, {}).get(dataset)]
            lin_vals = [results['co-evolve'].get(m, {}).get(dataset, 0) for m in models if results['co-evolve'].get(m, {}).get(dataset)]

            iter_avg = sum(iter_vals) / len(iter_vals) if iter_vals else 0
            lin_avg = sum(lin_vals) / len(lin_vals) if lin_vals else 0
            diff = lin_avg - iter_avg

            lines.append(f"{dataset:<15}: Self-Evolve={iter_avg:.4f}, Co-Evolve={lin_avg:.4f}, Δ={diff:+.4f}")

        lines.append("")
        lines.append("=" * 100)

        return "\n".join(lines)

    def print_table(self):
        """Print the comparison table."""
        print(self.generate_comparison_table())


# ==============================================================================
# Confidence Analyzer (for debugging softmax selection issues)
# ==============================================================================

class ConfidenceAnalyzer:
    """Analyze confidence scoring and selection issues in co-evolve."""

    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        self.problems = self._load_checkpoint()

    def _load_checkpoint(self) -> List[Dict]:
        """Load checkpoint data."""
        with open(self.checkpoint_path, 'rb') as f:
            return pickle.load(f)

    def analyze_confidence_distribution(self) -> Dict[str, Any]:
        """Analyze the distribution of confidence scores."""
        all_confidences = []
        high_conf_count = 0
        low_conf_count = 0
        none_target_count = 0
        mutation_target_count = 0

        target_distribution = Counter()

        for problem in self.problems:
            pool = problem.pool if hasattr(problem, 'pool') else None
            if not pool:
                continue

            candidates = pool.candidates if hasattr(pool, 'candidates') else []

            for cand in candidates:
                conf = cand.confidence
                next_target = cand.next_target or 'UNKNOWN'

                all_confidences.append(conf)
                target_distribution[next_target] += 1

                if conf >= 8.0:
                    high_conf_count += 1
                elif conf < 5.0:
                    low_conf_count += 1

                if next_target == 'NONE':
                    none_target_count += 1
                elif next_target and next_target not in ['UNKNOWN', None]:
                    mutation_target_count += 1

        # Compute statistics
        if all_confidences:
            avg_conf = sum(all_confidences) / len(all_confidences)
            sorted_conf = sorted(all_confidences)
            median_conf = sorted_conf[len(sorted_conf) // 2]
            min_conf = min(all_confidences)
            max_conf = max(all_confidences)
        else:
            avg_conf = median_conf = min_conf = max_conf = 0

        return {
            'total_candidates': len(all_confidences),
            'avg_confidence': avg_conf,
            'median_confidence': median_conf,
            'min_confidence': min_conf,
            'max_confidence': max_conf,
            'high_confidence_count': high_conf_count,
            'low_confidence_count': low_conf_count,
            'none_target_count': none_target_count,
            'mutation_target_count': mutation_target_count,
            'target_distribution': dict(target_distribution),
        }

    def analyze_selection_issues(self) -> Dict[str, Any]:
        """Analyze issues with confidence-based selection."""
        issues = {
            'problems_with_zero_conf': 0,
            'problems_all_none_target': 0,
            'high_conf_wrong': 0,  # Would need gold SQL to verify
            'confidence_ties': 0,
        }

        for prob_idx, problem in enumerate(self.problems):
            pool = problem.pool if hasattr(problem, 'pool') else None
            if not pool:
                continue

            candidates = pool.candidates if hasattr(pool, 'candidates') else []
            if not candidates:
                continue

            confidences = [c.confidence for c in candidates]
            targets = [c.next_target for c in candidates]

            # Check for all-zero confidence
            if all(c == 0 for c in confidences):
                issues['problems_with_zero_conf'] += 1

            # Check for all NONE targets
            if all(t == 'NONE' or t is None for t in targets):
                issues['problems_all_none_target'] += 1

            # Check for confidence ties
            max_conf = max(confidences)
            if confidences.count(max_conf) > 1:
                issues['confidence_ties'] += 1

        issues['total_problems'] = len(self.problems)
        return issues

    def print_report(self):
        """Print a comprehensive confidence analysis report."""
        print("=" * 80)
        print("CONFIDENCE ANALYSIS REPORT")
        print("=" * 80)
        print(f"Checkpoint: {self.checkpoint_path}")
        print()

        dist = self.analyze_confidence_distribution()
        print("[Confidence Distribution]")
        print(f"  Total candidates: {dist['total_candidates']}")
        print(f"  Average confidence: {dist['avg_confidence']:.2f}")
        print(f"  Median confidence: {dist['median_confidence']:.2f}")
        print(f"  Range: [{dist['min_confidence']:.2f}, {dist['max_confidence']:.2f}]")
        print(f"  High confidence (>=8): {dist['high_confidence_count']}")
        print(f"  Low confidence (<5): {dist['low_confidence_count']}")
        print()

        print("[Target Distribution]")
        for target, count in sorted(dist['target_distribution'].items(), key=lambda x: -x[1]):
            print(f"  {target}: {count}")
        print()

        issues = self.analyze_selection_issues()
        print("[Selection Issues]")
        print(f"  Total problems: {issues['total_problems']}")
        print(f"  Problems with all-zero confidence: {issues['problems_with_zero_conf']}")
        print(f"  Problems with all NONE targets: {issues['problems_all_none_target']}")
        print(f"  Problems with confidence ties: {issues['confidence_ties']}")
        print()

        # Key insight: normalization issues
        if dist['avg_confidence'] < 5:
            print("[WARNING] Low average confidence - may indicate normalization issues")
        if issues['problems_with_zero_conf'] > issues['total_problems'] * 0.3:
            print("[WARNING] Many problems have all-zero confidence - softmax selection will fail")

        print("=" * 80)


# ==============================================================================
# CLI
# ==============================================================================

def cmd_compare_methods(args):
    """Compare self-evolve vs co-evolve methods."""
    analyzer = MethodComparisonAnalyzer(base_dir=args.base_dir)
    analyzer.print_table()

    if args.output:
        table = analyzer.generate_comparison_table()
        with open(args.output, 'w') as f:
            f.write(table)
        print(f"\nTable saved to: {args.output}")


def cmd_generate_tables(args):
    """Generate tables for each M and T combination."""
    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    methods = ['self-evolve', 'co-evolve']
    datasets = ['bird', 'spider-dev', 'spider-test']
    M_values = [1, 2, 4]
    T_values = [1, 2, 3, 4]

    def fmt_delta(v):
        if v > 0:
            return f"+{v:.2f}"
        elif v < 0:
            return f"{v:.2f}"
        else:
            return "0.00"

    def collect_mt_results(M: int, T: int) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Collect results for specific M and T values.
        Returns: {method: {model: {dataset: value}}}
        """
        results = defaultdict(lambda: defaultdict(dict))

        for method in methods:
            pattern = str(base_dir / method / '*/origin/*/grid_search_results.csv')
            for csv_file in glob.glob(pattern):
                path = Path(csv_file)
                parts = path.parts
                model = parts[-4]
                dataset = parts[-2]

                try:
                    with open(csv_file) as f:
                        reader = list(csv.DictReader(f))
                        for row in reader:
                            if int(row['M']) == M and int(row['T']) == T:
                                maj_keys = sorted(
                                    [key for key in row.keys() if key.startswith('maj@')],
                                    key=lambda key: int(key.split('@')[-1]),
                                    reverse=True,
                                )
                                val = 'N/A'
                                for key in maj_keys:
                                    val = row.get(key, 'N/A')
                                    if val != 'N/A':
                                        break
                                if val == 'N/A':
                                    val = row.get('greedy', '0')
                                results[method][model][dataset] = float(val)
                                break
                except Exception as e:
                    print(f"Error reading {csv_file}: {e}")

        return results

    def generate_table(M: int, T: int, results: Dict) -> str:
        """Generate table for specific M and T."""
        all_models = set()
        for method in methods:
            all_models.update(results[method].keys())
        models = sorted(all_models)

        lines = []
        lines.append("=" * 120)
        lines.append(f"ITERATION vs LINEAGE (M={M}, T={T}, limit=200)")
        lines.append("=" * 120)
        lines.append("")
        lines.append(f"{'Model':<15} | {'BIRD':<28} | {'Spider-Dev':<28} | {'Spider-Test':<28}")
        lines.append(f"{'':<15} | {'Iter':<8} {'Lin':<8} {'Δ':<10} | {'Iter':<8} {'Lin':<8} {'Δ':<10} | {'Iter':<8} {'Lin':<8} {'Δ':<10}")
        lines.append("-" * 120)

        for model in models:
            bird_i = results['self-evolve'].get(model, {}).get('bird', 0) * 100
            bird_l = results['co-evolve'].get(model, {}).get('bird', 0) * 100
            sdev_i = results['self-evolve'].get(model, {}).get('spider-dev', 0) * 100
            sdev_l = results['co-evolve'].get(model, {}).get('spider-dev', 0) * 100
            stest_i = results['self-evolve'].get(model, {}).get('spider-test', 0) * 100
            stest_l = results['co-evolve'].get(model, {}).get('spider-test', 0) * 100

            lines.append(f"{model:<15} | {bird_i:<8.2f} {bird_l:<8.2f} {fmt_delta(bird_l - bird_i):<10} | "
                         f"{sdev_i:<8.2f} {sdev_l:<8.2f} {fmt_delta(sdev_l - sdev_i):<10} | "
                         f"{stest_i:<8.2f} {stest_l:<8.2f} {fmt_delta(stest_l - stest_i):<10}")

        lines.append("-" * 120)

        # AVG row
        def calc_avg(method, dataset):
            vals = [results[method].get(m, {}).get(dataset, 0) for m in models if results[method].get(m, ).get(dataset)]
            return sum(vals) / len(vals) * 100 if vals else 0

        bird_i_avg, bird_l_avg = calc_avg('self-evolve', 'bird'), calc_avg('co-evolve', 'bird')
        sdev_i_avg, sdev_l_avg = calc_avg('self-evolve', 'spider-dev'), calc_avg('co-evolve', 'spider-dev')
        stest_i_avg, stest_l_avg = calc_avg('self-evolve', 'spider-test'), calc_avg('co-evolve', 'spider-test')

        lines.append(f"{'AVG':<15} | {bird_i_avg:<8.2f} {bird_l_avg:<8.2f} {fmt_delta(bird_l_avg - bird_i_avg):<10} | "
                     f"{sdev_i_avg:<8.2f} {sdev_l_avg:<8.2f} {fmt_delta(sdev_l_avg - sdev_i_avg):<10} | "
                     f"{stest_i_avg:<8.2f} {stest_l_avg:<8.2f} {fmt_delta(stest_l_avg - stest_i_avg):<10}")
        lines.append("=" * 120)

        return "\n".join(lines)

    # Generate 3 files (one per M value), each containing T=1,2,3,4 tables
    for M in M_values:
        all_tables = []
        for T in T_values:
            results = collect_mt_results(M, T)
            table = generate_table(M, T, results)
            all_tables.append(table)

        output_file = output_dir / f"M{M}.txt"
        content = "\n\n".join(all_tables)
        with open(output_file, 'w') as f:
            f.write(content)
        print(f"Saved: {output_file}")

    # Generate 4 files (one per T value), each containing M=1,2,4 tables
    for T in T_values:
        all_tables = []
        for M in M_values:
            results = collect_mt_results(M, T)
            table = generate_table(M, T, results)
            all_tables.append(table)

        output_file = output_dir / f"T{T}.txt"
        content = "\n\n".join(all_tables)
        with open(output_file, 'w') as f:
            f.write(content)
        print(f"Saved: {output_file}")


def cmd_confidence(args):
    """Analyze confidence scoring."""
    analyzer = ConfidenceAnalyzer(checkpoint_path=args.checkpoint)
    analyzer.print_report()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='TTS² Analysis Tools')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # compare-methods command
    cmp_parser = subparsers.add_parser('compare-methods', help='Compare self-evolve vs co-evolve methods')
    cmp_parser.add_argument('--base-dir', type=str, default='eval_tmp/inference/limit200',
                           help='Base directory for results')
    cmp_parser.add_argument('--output', type=str, help='Output file for table')

    # generate-tables command
    gen_parser = subparsers.add_parser('generate-tables', help='Generate separate tables for each method')
    gen_parser.add_argument('--base-dir', type=str, default='eval_tmp/inference/limit200',
                           help='Base directory for results')
    gen_parser.add_argument('--output-dir', type=str, required=True,
                           help='Output directory for tables')

    # confidence command
    conf_parser = subparsers.add_parser('confidence', help='Analyze confidence scoring')
    conf_parser.add_argument('--checkpoint', type=str, required=True, help='Checkpoint file')

    args = parser.parse_args()

    if args.command == 'compare-methods':
        cmd_compare_methods(args)
    elif args.command == 'generate-tables':
        cmd_generate_tables(args)
    elif args.command == 'confidence':
        cmd_confidence(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
