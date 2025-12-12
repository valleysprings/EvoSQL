#!/usr/bin/env python3
"""
Analyze debug.jsonl files from on-the-fly debugging.

This script analyzes the debug logs to understand:
1. Verifier false positive patterns (high confidence but wrong)
2. Problem-level statistics with full SQL details
3. Iteration-by-iteration trends
4. Cross-model/training comparison

Usage:
    # Analyze single model with full details
    python -m debug.analyze_debug_log logs/debug/limit200/v3/bird/origin/qwen3-4b/debug.jsonl -v

    # Compare across models
    python -m debug.analyze_debug_log --compare \
        logs/debug/limit200/v3/bird/origin/qwen3-4b/debug.jsonl \
        logs/debug/limit200/v3/bird/origin/qwen3-30b/debug.jsonl

    # Output detailed report
    python -m debug.analyze_debug_log logs/debug/limit200/v3/bird/origin/qwen3-4b/debug.jsonl --output report.json
"""

import json
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Any, Optional
import re
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.parsing_utils import extract_sql_from_response


def load_debug_log(path: str) -> List[Dict]:
    """Load debug.jsonl file."""
    entries = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries


def analyze_single_log(entries: List[Dict]) -> Dict:
    """Analyze a single debug log file."""

    # Filter out SUMMARY entries
    data_entries = [e for e in entries if e.get('type') != 'SUMMARY']
    summary_entries = [e for e in entries if e.get('type') == 'SUMMARY']

    # Basic stats
    stats = {
        'total_log_entries': len(data_entries),
        'type_counts': Counter(e['type'] for e in data_entries),
        'iteration_counts': Counter(e['iteration'] for e in data_entries),
        'phase_counts': Counter(e['phase'] for e in data_entries),
    }

    # Problem-level analysis
    prob_stats = defaultdict(lambda: {
        'types': Counter(),
        'iterations': set(),
        'db_id': None,
        'question': None,
        'gold_sql': None,
        'gold_result': None,
        'wrong_sqls': [],
    })

    for e in data_entries:
        prob_idx = e.get('prob_idx')
        if prob_idx is None:
            continue

        prob_stats[prob_idx]['types'][e['type']] += 1
        prob_stats[prob_idx]['iterations'].add(e['iteration'])
        prob_stats[prob_idx]['db_id'] = e.get('db_id')
        prob_stats[prob_idx]['question'] = e.get('question', '')
        # Keep gold_sql and gold_result if available (prefer non-empty)
        if e.get('gold_sql') and not prob_stats[prob_idx]['gold_sql']:
            prob_stats[prob_idx]['gold_sql'] = e.get('gold_sql', '')
        if e.get('gold_result_preview') and not prob_stats[prob_idx]['gold_result']:
            prob_stats[prob_idx]['gold_result'] = e.get('gold_result_preview', '')

        # Track wrong SQLs (HIGH_CONF_NONE_WRONG)
        if e['type'] == 'HIGH_CONF_NONE_WRONG':
            # Clean pred_sql: extract pure SQL from response (remove comments, code blocks)
            raw_pred_sql = e.get('pred_sql', '')
            clean_pred_sql = extract_sql_from_response(raw_pred_sql) if raw_pred_sql else ''

            prob_stats[prob_idx]['wrong_sqls'].append({
                'pred_sql': clean_pred_sql,  # Use cleaned SQL
                'confidence': e.get('confidence'),
                'verifier_scores': e.get('verifier_scores'),
                'iteration': e['iteration'],
                'phase': e['phase'],
                'pred_result': e.get('cand_result_preview', ''),
                'gold_result': e.get('gold_result_preview', ''),
            })

    # Convert to regular dict and sets to lists
    prob_stats_final = {}
    for k, v in prob_stats.items():
        # Deduplicate wrong_sqls by SQL content, but keep iteration info
        # Sort by iteration first (iter 0 = greedy, elicit phase first)
        sorted_wrong = sorted(v['wrong_sqls'], key=lambda x: (x['iteration'], x['phase'] != 'elicit'))

        seen_sqls = set()
        unique_wrong = []
        for ws in sorted_wrong:
            sql_key = ws['pred_sql'].strip()
            if sql_key not in seen_sqls:
                seen_sqls.add(sql_key)
                unique_wrong.append(ws)

        # Also group by iteration for summary
        by_iteration = {}
        for ws in v['wrong_sqls']:
            iter_num = ws['iteration']
            if iter_num not in by_iteration:
                by_iteration[iter_num] = []
            by_iteration[iter_num].append(ws)

        prob_stats_final[k] = {
            'types': dict(v['types']),
            'iterations': sorted(list(v['iterations'])),
            'db_id': v['db_id'],
            'question': v['question'],
            'gold_sql': v['gold_sql'],
            'gold_result': v['gold_result'],
            'wrong_sqls': unique_wrong,  # All unique wrong SQLs, sorted by iteration
            'wrong_by_iteration': {i: len(ws_list) for i, ws_list in by_iteration.items()},  # Count per iteration
            'num_wrong_entries': len(v['wrong_sqls']),  # Total log entries
            'num_unique_wrong': len(unique_wrong),  # Unique wrong SQLs
        }

    # Categorize problems
    all_wrong_probs = [k for k, v in prob_stats_final.items() if v['types'].get('HIGH_CONF_NONE_WRONG', 0) > 0]
    persistent_wrong = [k for k, v in prob_stats_final.items()
                       if len(v['iterations']) >= 3 and v['types'].get('HIGH_CONF_NONE_WRONG', 0) > 0]

    stats['unique_problems'] = len(prob_stats_final)
    stats['problems_with_fp'] = len(all_wrong_probs)  # FP = false positive
    stats['persistent_fp_problems'] = len(persistent_wrong)
    stats['problem_stats'] = prob_stats_final
    stats['summaries'] = summary_entries

    # Error pattern analysis
    error_patterns = analyze_error_patterns(data_entries)
    stats['error_patterns'] = error_patterns

    return stats


def analyze_error_patterns(entries: List[Dict]) -> Dict:
    """Analyze common error patterns in wrong predictions."""

    wrong_entries = [e for e in entries if e.get('type') == 'HIGH_CONF_NONE_WRONG']

    patterns = {
        'missing_where': 0,
        'wrong_column': 0,
        'wrong_table': 0,
        'wrong_join': 0,
        'wrong_aggregation': 0,
        'extra_conditions': 0,
        'null_result': 0,
        'result_count_mismatch': 0,
    }

    for e in wrong_entries:
        pred_sql = e.get('pred_sql', '').lower()
        gold_sql = e.get('gold_sql', '').lower()
        cand_result = str(e.get('cand_result_preview', ''))
        gold_result = str(e.get('gold_result_preview', ''))

        # Check for null results
        if 'none' in cand_result.lower() or '[]' in cand_result:
            patterns['null_result'] += 1

        # Check for result count mismatch
        pred_count = cand_result.count('[')
        gold_count = gold_result.count('(')
        if pred_count != gold_count and pred_count > 0 and gold_count > 0:
            patterns['result_count_mismatch'] += 1

        # Check for missing WHERE
        if 'where' in gold_sql and 'where' not in pred_sql:
            patterns['missing_where'] += 1

        # Check for different aggregations
        gold_agg = set(re.findall(r'\b(count|sum|avg|max|min)\s*\(', gold_sql))
        pred_agg = set(re.findall(r'\b(count|sum|avg|max|min)\s*\(', pred_sql))
        if gold_agg != pred_agg:
            patterns['wrong_aggregation'] += 1

    return patterns


def print_analysis(stats: Dict, verbose: bool = False, show_all: bool = False):
    """Print analysis results."""

    print("\n" + "=" * 100)
    print("DEBUG LOG ANALYSIS - Verifier False Positive Report")
    print("=" * 100)

    print(f"\n[Overview]")
    print(f"  Total log entries: {stats['total_log_entries']} (每个高置信度错误候选记一条)")
    print(f"  Unique problems in log: {stats['unique_problems']}")
    print(f"  Problems with FALSE POSITIVE: {stats['problems_with_fp']} (verifier说对但实际错)")
    print(f"  Persistent FP (>=3 iters): {stats['persistent_fp_problems']}")

    print(f"\n[Type Distribution]")
    for t, c in stats['type_counts'].most_common():
        pct = c / stats['total_log_entries'] * 100
        desc = {
            'HIGH_CONF_NONE_WRONG': 'verifier满分但执行结果错误',
            'HIGH_CONF_MINORITY': '高置信度但结果与多数不一致',
            'HIGH_CONF_NONE_MINORITY': 'verifier说对但与多数不一致',
        }.get(t, '')
        print(f"  {t}: {c} ({pct:.1f}%) - {desc}")

    print(f"\n[By Iteration]")
    for i, c in sorted(stats['iteration_counts'].items()):
        print(f"  Iteration {i}: {c} entries")

    print(f"\n[Error Patterns in FALSE POSITIVES]")
    for pattern, count in sorted(stats['error_patterns'].items(), key=lambda x: -x[1]):
        if count > 0:
            print(f"  {pattern}: {count}")

    # Show problems with details
    problem_stats = stats['problem_stats']
    wrong_probs = sorted(
        [(k, v) for k, v in problem_stats.items() if v['num_unique_wrong'] > 0],
        key=lambda x: -x[1]['num_unique_wrong']
    )

    num_to_show = len(wrong_probs) if show_all else min(10, len(wrong_probs))

    print(f"\n{'=' * 100}")
    print(f"FALSE POSITIVE PROBLEMS (showing {num_to_show}/{len(wrong_probs)})")
    print("=" * 100)

    for prob_idx, pstats in wrong_probs[:num_to_show]:
        print(f"\n{'─' * 100}")
        print(f"Problem {prob_idx} | DB: {pstats['db_id']} | FP count: {pstats['num_unique_wrong']}")
        print(f"{'─' * 100}")

        print(f"\n[Question]")
        print(f"  {pstats['question']}")

        print(f"\n[Gold SQL]")
        for line in pstats['gold_sql'].split('\n'):
            print(f"  {line}")

        print(f"\n[Gold Result]")
        print(f"  {pstats['gold_result']}")

        if verbose or show_all:
            print(f"\n[Wrong Predictions] ({len(pstats['wrong_sqls'])} unique)")
            for i, ws in enumerate(pstats['wrong_sqls'][:5]):  # Show up to 5
                print(f"\n  --- Wrong #{i+1} (iter={ws['iteration']}, phase={ws['phase']}) ---")
                print(f"  Confidence: {ws['confidence']}")
                print(f"  Verifier Scores: {ws['verifier_scores']}")
                print(f"  Pred SQL:")
                for line in ws['pred_sql'].split('\n'):
                    print(f"    {line}")
                print(f"  Pred Result: {ws['pred_result']}")
                print(f"  Gold Result: {ws['gold_result']}")

            if len(pstats['wrong_sqls']) > 5:
                print(f"\n  ... and {len(pstats['wrong_sqls']) - 5} more wrong predictions")

    print(f"\n{'=' * 100}")


def compare_logs(log_paths: List[str]) -> Dict:
    """Compare multiple debug logs."""

    results = {}
    for path in log_paths:
        name = extract_config_name(path)
        entries = load_debug_log(path)
        results[name] = analyze_single_log(entries)

    # Cross-compare
    comparison = {
        'configs': list(results.keys()),
        'per_config': {},
        'common_wrong': [],
        'unique_wrong': {},
        'problem_details': {},  # Full problem details with per-model wrong SQLs
    }

    # Per-config summary
    for name, stats in results.items():
        comparison['per_config'][name] = {
            'total_log_entries': stats['total_log_entries'],
            'problems_with_fp': stats['problems_with_fp'],
            'persistent_fp': stats['persistent_fp_problems'],
            'type_counts': dict(stats['type_counts']),
        }

    # Find common and unique wrong problems
    all_wrong_sets = {}
    for name, stats in results.items():
        wrong_probs = set(
            k for k, v in stats['problem_stats'].items()
            if v['types'].get('HIGH_CONF_NONE_WRONG', 0) > 0
        )
        all_wrong_sets[name] = wrong_probs

    # Common wrong (in all configs)
    if all_wrong_sets:
        common = set.intersection(*all_wrong_sets.values())
        comparison['common_wrong'] = sorted(list(common))

    # Unique wrong (only in one config)
    for name, wrong_set in all_wrong_sets.items():
        others = set.union(*[s for n, s in all_wrong_sets.items() if n != name]) if len(all_wrong_sets) > 1 else set()
        unique = wrong_set - others
        comparison['unique_wrong'][name] = sorted(list(unique))

    # Collect FULL problem details for ALL common problems
    # Include wrong SQLs from EACH model
    for prob_idx in comparison['common_wrong']:  # All common problems, not just 20
        problem_info = {
            'db_id': None,
            'question': None,
            'gold_sql': None,
            'gold_result': None,
            'per_model_errors': {},  # Each model's wrong predictions
        }

        for config_name, stats in results.items():
            pstats = stats['problem_stats'].get(prob_idx)
            if pstats:
                # Get common info from first available
                if problem_info['db_id'] is None:
                    problem_info['db_id'] = pstats['db_id']
                    problem_info['question'] = pstats['question']
                    problem_info['gold_sql'] = pstats['gold_sql']
                    problem_info['gold_result'] = pstats['gold_result']

                # Collect this model's wrong predictions
                if pstats['wrong_sqls']:
                    # Get 1 representative error per iteration (T=0,1,2,3...)
                    # This ensures we capture patterns across all iterations
                    model_errors = []
                    seen_iters = set()
                    for ws in pstats['wrong_sqls']:
                        iter_num = ws['iteration']
                        if iter_num not in seen_iters:
                            seen_iters.add(iter_num)
                            model_errors.append({
                                'iteration': ws['iteration'],
                                'phase': ws['phase'],
                                'pred_sql': ws['pred_sql'],
                                'pred_result': ws['pred_result'],
                                'confidence': ws['confidence'],
                                'verifier_scores': ws['verifier_scores'],
                            })
                    problem_info['per_model_errors'][config_name] = model_errors

        comparison['problem_details'][prob_idx] = problem_info

    # Also collect unique problem details
    comparison['unique_problem_details'] = {}
    for config_name, unique_probs in comparison['unique_wrong'].items():
        for prob_idx in unique_probs:
            pstats = results[config_name]['problem_stats'].get(prob_idx)
            if pstats:
                key = f"{config_name}:{prob_idx}"
                comparison['unique_problem_details'][key] = {
                    'config': config_name,
                    'prob_idx': prob_idx,
                    'db_id': pstats['db_id'],
                    'question': pstats['question'],
                    'gold_sql': pstats['gold_sql'],
                    'gold_result': pstats['gold_result'],
                    'wrong_sqls': pstats['wrong_sqls'][:3],  # Top 3 wrong
                }

    return comparison, results


def extract_config_name(path: str) -> str:
    """Extract config name from path like .../v3/bird/origin/qwen3-4b/debug.jsonl"""
    parts = Path(path).parts
    # Find pattern: version/dataset/training/model
    try:
        idx = parts.index('debug') if 'debug' in parts else -1
        if idx > 0:
            # logs/debug/limit200/v3/bird/origin/qwen3-4b
            relevant = parts[idx+1:-1]  # Skip 'debug.jsonl'
            return '/'.join(relevant[-4:])  # v3/bird/origin/qwen3-4b
    except:
        pass
    return Path(path).stem


def print_comparison(comparison: Dict, results: Dict, verbose: bool = False):
    """Print comparison results."""

    print("\n" + "=" * 100)
    print("CROSS-CONFIG FALSE POSITIVE COMPARISON")
    print("=" * 100)

    print(f"\n[Per-Config Summary]")
    print(f"{'Config':<40} | {'FP Probs':>8} | {'Persist':>7} | {'Log Entries':>11}")
    print(f"{'-'*40}-+-{'-'*8}-+-{'-'*7}-+-{'-'*11}")

    for name, stats in comparison['per_config'].items():
        print(f"{name:<40} | {stats['problems_with_fp']:>8} | {stats['persistent_fp']:>7} | {stats['total_log_entries']:>11}")

    print(f"\n[Common FP Problems (in ALL configs)]: {len(comparison['common_wrong'])}")
    if comparison['common_wrong']:
        print(f"  Problem indices: {comparison['common_wrong']}")

    print(f"\n[Unique FP Problems (only in one config)]")
    for name, probs in comparison['unique_wrong'].items():
        print(f"  {name}: {len(probs)} unique")
        if probs:
            print(f"    Indices: {probs}")

    # Show details for common problems
    if verbose and comparison['problem_details']:
        print(f"\n{'=' * 100}")
        print(f"COMMON FALSE POSITIVE PROBLEMS - FULL DETAILS ({len(comparison['problem_details'])} problems)")
        print("=" * 100)

        for prob_idx, details in comparison['problem_details'].items():
            print(f"\n{'─' * 100}")
            print(f"Problem {prob_idx} | DB: {details['db_id']}")
            print(f"{'─' * 100}")

            print(f"\n[Question]")
            print(f"  {details['question']}")

            print(f"\n[Gold SQL]")
            if details['gold_sql']:
                for line in details['gold_sql'].split('\n'):
                    print(f"  {line}")
            else:
                print(f"  (not available)")

            print(f"\n[Gold Result]")
            print(f"  {details['gold_result']}")

            print(f"\n[Per-Model Wrong Predictions]")
            for model_name, errors in details.get('per_model_errors', {}).items():
                # Extract short model name
                short_name = model_name.split('/')[-1] if '/' in model_name else model_name
                print(f"\n  === {short_name} ({len(errors)} unique wrong) ===")

                for i, err in enumerate(errors[:2]):  # Show top 2 per model
                    iter_info = f"iter={err.get('iteration', '?')}, phase={err.get('phase', '?')}"
                    print(f"\n  [{i+1}] ({iter_info}) Confidence: {err['confidence']}, Scores: {err['verifier_scores']}")
                    print(f"  Pred SQL:")
                    for line in err['pred_sql'].split('\n')[:10]:  # Limit lines
                        print(f"    {line}")
                    if len(err['pred_sql'].split('\n')) > 10:
                        print(f"    ...")
                    print(f"  Pred Result: {err['pred_result'][:200]}...")

        # Show unique problems if verbose
        if comparison.get('unique_problem_details'):
            print(f"\n{'=' * 100}")
            print(f"UNIQUE FALSE POSITIVE PROBLEMS - MODEL SPECIFIC ({len(comparison['unique_problem_details'])} problems)")
            print("=" * 100)

            for key, details in list(comparison['unique_problem_details'].items())[:20]:  # Limit to 20
                print(f"\n{'─' * 100}")
                print(f"Problem {details['prob_idx']} | DB: {details['db_id']} | ONLY in: {details['config']}")
                print(f"{'─' * 100}")

                print(f"\n[Question]")
                print(f"  {details['question']}")

                print(f"\n[Gold SQL]")
                if details['gold_sql']:
                    for line in details['gold_sql'].split('\n'):
                        print(f"  {line}")

                print(f"\n[Gold Result]")
                print(f"  {details['gold_result']}")

                if details['wrong_sqls']:
                    ws = details['wrong_sqls'][0]
                    print(f"\n[Wrong Prediction Example]")
                    print(f"  Confidence: {ws['confidence']}, Scores: {ws['verifier_scores']}")
                    print(f"  Pred SQL:")
                    for line in ws['pred_sql'].split('\n')[:8]:
                        print(f"    {line}")
                    print(f"  Pred Result: {ws['pred_result'][:150]}...")

    print(f"\n{'=' * 100}")


def main():
    parser = argparse.ArgumentParser(description='Analyze debug.jsonl files')
    parser.add_argument('paths', nargs='+', help='Path(s) to debug.jsonl file(s)')
    parser.add_argument('--compare', action='store_true', help='Compare multiple logs')
    parser.add_argument('--output', type=str, help='Output JSON file')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show detailed SQL examples')
    parser.add_argument('--all', '-a', action='store_true', help='Show all problems (not just top 10)')
    args = parser.parse_args()

    if args.compare and len(args.paths) > 1:
        # Compare mode
        comparison, results = compare_logs(args.paths)
        print_comparison(comparison, results, verbose=args.verbose)

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(comparison, f, indent=2, default=str, ensure_ascii=False)
            print(f"\nComparison saved to: {args.output}")
    else:
        # Single log analysis
        for path in args.paths:
            print(f"\nAnalyzing: {path}")
            entries = load_debug_log(path)
            stats = analyze_single_log(entries)
            print_analysis(stats, verbose=args.verbose, show_all=args.all)

            if args.output:
                output_path = args.output
                if len(args.paths) > 1:
                    output_path = f"{Path(args.output).stem}_{Path(path).parent.name}.json"
                with open(output_path, 'w') as f:
                    # Include full problem details
                    json_stats = {
                        'total_log_entries': stats['total_log_entries'],
                        'unique_problems': stats['unique_problems'],
                        'problems_with_fp': stats['problems_with_fp'],
                        'persistent_fp_problems': stats['persistent_fp_problems'],
                        'type_counts': dict(stats['type_counts']),
                        'error_patterns': stats['error_patterns'],
                        'problems': stats['problem_stats'],
                    }
                    json.dump(json_stats, f, indent=2, default=str, ensure_ascii=False)
                print(f"\nFull report saved to: {output_path}")


if __name__ == '__main__':
    main()
