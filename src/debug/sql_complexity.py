#!/usr/bin/env python3
"""
Analyze SQL complexity using sqlglot.

Extracts detailed metrics:
- Number of tables
- Number of JOINs (and types)
- Number of WHERE conditions
- Number of HAVING conditions
- Aggregation functions (count, type)
- Subqueries
- GROUP BY / ORDER BY columns

Usage:
    python -m debug.sql_complexity logs/debug/analysis/limit200/v3/bird/origin_comparison.json
"""

import json
import argparse
from collections import Counter, defaultdict
from typing import Dict, List, Any, Optional
import sqlglot
from sqlglot import exp


def analyze_sql_complexity(sql: str) -> Dict[str, Any]:
    """Analyze SQL complexity using sqlglot."""
    if not sql or not sql.strip():
        return {'error': 'empty_sql'}

    # Strip comments
    sql_clean = sql.strip()
    if sql_clean.startswith('--'):
        # Remove leading comment lines
        lines = sql_clean.split('\n')
        sql_clean = '\n'.join(l for l in lines if not l.strip().startswith('--'))
    if sql_clean.startswith('/*'):
        # Remove block comment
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
        'tables': [],
        'num_tables': 0,
        'joins': [],
        'num_joins': 0,
        'join_types': [],
        'aggregations': [],
        'num_aggregations': 0,
        'where_conditions': 0,
        'having_conditions': 0,
        'group_by_cols': 0,
        'order_by_cols': 0,
        'subqueries': 0,
        'distinct': False,
        'limit': False,
        'union': False,
    }

    # Extract tables
    for table in parsed.find_all(exp.Table):
        table_name = table.name
        if table_name:
            metrics['tables'].append(table_name)
    metrics['num_tables'] = len(set(metrics['tables']))

    # Extract JOINs
    for join in parsed.find_all(exp.Join):
        join_type = 'INNER'  # default
        if isinstance(join, exp.Join):
            # Get join kind
            if join.args.get('kind'):
                join_type = join.args['kind'].upper()
            elif join.args.get('side'):
                join_type = f"{join.args['side'].upper()} JOIN"
        metrics['joins'].append(join_type)
        metrics['join_types'].append(join_type)
    metrics['num_joins'] = len(metrics['joins'])

    # Extract aggregations
    agg_types = (exp.Count, exp.Sum, exp.Avg, exp.Max, exp.Min)
    for agg in parsed.find_all(agg_types):
        agg_name = type(agg).__name__.upper()
        metrics['aggregations'].append(agg_name)
    metrics['num_aggregations'] = len(metrics['aggregations'])

    # Count WHERE conditions (approximate by counting AND/OR + 1)
    for where in parsed.find_all(exp.Where):
        # Count predicates
        num_and = len(list(where.find_all(exp.And)))
        num_or = len(list(where.find_all(exp.Or)))
        metrics['where_conditions'] = 1 + num_and + num_or

    # Count HAVING conditions
    for having in parsed.find_all(exp.Having):
        num_and = len(list(having.find_all(exp.And)))
        num_or = len(list(having.find_all(exp.Or)))
        metrics['having_conditions'] = 1 + num_and + num_or

    # GROUP BY columns
    for group in parsed.find_all(exp.Group):
        metrics['group_by_cols'] = len(list(group.find_all(exp.Column)))

    # ORDER BY columns
    for order in parsed.find_all(exp.Order):
        metrics['order_by_cols'] = len(list(order.find_all(exp.Ordered)))

    # Subqueries
    metrics['subqueries'] = len(list(parsed.find_all(exp.Subquery)))

    # DISTINCT
    metrics['distinct'] = len(list(parsed.find_all(exp.Distinct))) > 0

    # LIMIT
    metrics['limit'] = parsed.find(exp.Limit) is not None

    # UNION
    metrics['union'] = len(list(parsed.find_all(exp.Union))) > 0

    return metrics


def compare_complexity(gold_metrics: Dict, pred_metrics: Dict) -> Dict[str, Any]:
    """Compare gold and pred SQL complexity."""
    if 'error' in gold_metrics or 'error' in pred_metrics:
        return {
            'gold_error': gold_metrics.get('error'),
            'pred_error': pred_metrics.get('error'),
        }

    diff = {
        'table_diff': pred_metrics['num_tables'] - gold_metrics['num_tables'],
        'join_diff': pred_metrics['num_joins'] - gold_metrics['num_joins'],
        'agg_diff': pred_metrics['num_aggregations'] - gold_metrics['num_aggregations'],
        'where_diff': pred_metrics['where_conditions'] - gold_metrics['where_conditions'],
        'having_diff': pred_metrics['having_conditions'] - gold_metrics['having_conditions'],
        'subquery_diff': pred_metrics['subqueries'] - gold_metrics['subqueries'],

        # Categorical differences
        'missing_join': gold_metrics['num_joins'] > 0 and pred_metrics['num_joins'] == 0,
        'extra_join': gold_metrics['num_joins'] == 0 and pred_metrics['num_joins'] > 0,
        'missing_agg': gold_metrics['num_aggregations'] > 0 and pred_metrics['num_aggregations'] == 0,
        'wrong_agg_count': gold_metrics['num_aggregations'] != pred_metrics['num_aggregations'],
        'agg_type_mismatch': set(gold_metrics['aggregations']) != set(pred_metrics['aggregations']),
        'missing_where': gold_metrics['where_conditions'] > 0 and pred_metrics['where_conditions'] == 0,
        'missing_group_by': gold_metrics['group_by_cols'] > 0 and pred_metrics['group_by_cols'] == 0,
        'missing_having': gold_metrics['having_conditions'] > 0 and pred_metrics['having_conditions'] == 0,

        # Details
        'gold_aggs': gold_metrics['aggregations'],
        'pred_aggs': pred_metrics['aggregations'],
        'gold_tables': gold_metrics['tables'],
        'pred_tables': pred_metrics['tables'],
        'gold_joins': gold_metrics['join_types'],
        'pred_joins': pred_metrics['join_types'],
    }

    return diff


def analyze_comparison_file(path: str) -> Dict:
    """Analyze all problems in comparison JSON with SQL complexity."""
    with open(path, 'r') as f:
        data = json.load(f)

    results = {
        'problems': {},
        'summary': {
            'total_problems': 0,
            'parse_errors': {'gold': 0, 'pred': 0},
            'pattern_counts': Counter(),
            'by_iteration': defaultdict(Counter),
            'by_model': defaultdict(Counter),
            'complexity_distribution': {
                'gold': {'tables': [], 'joins': [], 'aggs': [], 'where': []},
                'pred': {'tables': [], 'joins': [], 'aggs': [], 'where': []},
            },
        },
    }

    for prob_idx, details in data.get('problem_details', {}).items():
        gold_sql = details.get('gold_sql', '')
        gold_metrics = analyze_sql_complexity(gold_sql)

        prob_result = {
            'gold_sql': gold_sql,
            'gold_metrics': gold_metrics,
            'per_model': {},
        }

        if 'error' in gold_metrics:
            results['summary']['parse_errors']['gold'] += 1
        else:
            results['summary']['complexity_distribution']['gold']['tables'].append(gold_metrics['num_tables'])
            results['summary']['complexity_distribution']['gold']['joins'].append(gold_metrics['num_joins'])
            results['summary']['complexity_distribution']['gold']['aggs'].append(gold_metrics['num_aggregations'])
            results['summary']['complexity_distribution']['gold']['where'].append(gold_metrics['where_conditions'])

        for model_name, errors in details.get('per_model_errors', {}).items():
            short_model = model_name.split('/')[-1]
            model_results = []

            for err in errors:
                pred_sql = err.get('pred_sql', '')
                pred_metrics = analyze_sql_complexity(pred_sql)
                iteration = err.get('iteration', 0)

                if 'error' in pred_metrics:
                    results['summary']['parse_errors']['pred'] += 1
                else:
                    results['summary']['complexity_distribution']['pred']['tables'].append(pred_metrics['num_tables'])
                    results['summary']['complexity_distribution']['pred']['joins'].append(pred_metrics['num_joins'])
                    results['summary']['complexity_distribution']['pred']['aggs'].append(pred_metrics['num_aggregations'])
                    results['summary']['complexity_distribution']['pred']['where'].append(pred_metrics['where_conditions'])

                diff = compare_complexity(gold_metrics, pred_metrics)

                # Track patterns
                patterns_found = []
                if diff.get('missing_join'):
                    patterns_found.append('missing_join')
                if diff.get('extra_join'):
                    patterns_found.append('extra_join')
                if diff.get('agg_type_mismatch'):
                    patterns_found.append('agg_type_mismatch')
                if diff.get('wrong_agg_count'):
                    patterns_found.append('wrong_agg_count')
                if diff.get('missing_where'):
                    patterns_found.append('missing_where')
                if diff.get('missing_group_by'):
                    patterns_found.append('missing_group_by')
                if diff.get('missing_having'):
                    patterns_found.append('missing_having')

                for p in patterns_found:
                    results['summary']['pattern_counts'][p] += 1
                    results['summary']['by_iteration'][iteration][p] += 1
                    results['summary']['by_model'][short_model][p] += 1

                model_results.append({
                    'iteration': iteration,
                    'pred_sql': pred_sql,  # No truncation
                    'pred_metrics': pred_metrics,
                    'diff': diff,
                    'patterns': patterns_found,
                })

            prob_result['per_model'][short_model] = model_results

        results['problems'][prob_idx] = prob_result
        results['summary']['total_problems'] += 1

    return results


def print_analysis(results: Dict):
    """Print complexity analysis results."""
    summary = results['summary']

    print("\n" + "=" * 100)
    print("SQL COMPLEXITY ANALYSIS (using sqlglot)")
    print("=" * 100)

    print(f"\n[Summary]")
    print(f"  Total problems: {summary['total_problems']}")
    print(f"  Gold parse errors: {summary['parse_errors']['gold']}")
    print(f"  Pred parse errors: {summary['parse_errors']['pred']}")

    # Complexity distribution
    print(f"\n[Complexity Distribution]")
    for metric in ['tables', 'joins', 'aggs', 'where']:
        gold_vals = summary['complexity_distribution']['gold'][metric]
        pred_vals = summary['complexity_distribution']['pred'][metric]
        if gold_vals and pred_vals:
            gold_avg = sum(gold_vals) / len(gold_vals)
            pred_avg = sum(pred_vals) / len(pred_vals)
            print(f"  {metric:8s}: Gold avg={gold_avg:.2f}, Pred avg={pred_avg:.2f}")

    print(f"\n[Pattern Frequency (sqlglot-based)]")
    for pattern, count in summary['pattern_counts'].most_common():
        print(f"  {pattern}: {count}")

    print(f"\n[By Iteration]")
    for iter_num in sorted(summary['by_iteration'].keys()):
        counts = summary['by_iteration'][iter_num]
        total = sum(counts.values())
        print(f"  Iteration {iter_num}: {total} issues")
        for p, c in counts.most_common(3):
            print(f"    - {p}: {c}")

    print(f"\n[By Model]")
    for model in sorted(summary['by_model'].keys()):
        counts = summary['by_model'][model]
        total = sum(counts.values())
        print(f"  {model}: {total} issues")
        for p, c in counts.most_common(3):
            print(f"    - {p}: {c}")

    # Show some examples
    print(f"\n{'=' * 100}")
    print("EXAMPLE COMPLEXITY COMPARISONS")
    print("=" * 100)

    shown = 0
    for prob_idx, prob in results['problems'].items():
        if shown >= 5:
            break

        gold_m = prob['gold_metrics']
        if 'error' in gold_m:
            continue

        # Find a pred with interesting diff
        for model, model_results in prob['per_model'].items():
            for res in model_results[:1]:  # First error only
                if res['patterns']:
                    print(f"\n{'─' * 100}")
                    print(f"Problem {prob_idx} | {model} | Iter {res['iteration']}")
                    print(f"Patterns: {res['patterns']}")
                    print(f"\nGold: tables={gold_m['num_tables']}, joins={gold_m['num_joins']}, "
                          f"aggs={gold_m['aggregations']}, where={gold_m['where_conditions']}")
                    pred_m = res['pred_metrics']
                    if 'error' not in pred_m:
                        print(f"Pred: tables={pred_m['num_tables']}, joins={pred_m['num_joins']}, "
                              f"aggs={pred_m['aggregations']}, where={pred_m['where_conditions']}")
                    print(f"\nGold SQL: {prob['gold_sql'][:150]}...")
                    print(f"Pred SQL: {res['pred_sql'][:150]}...")
                    shown += 1
                    break
        if shown >= 5:
            break

    print(f"\n{'=' * 100}")


def main():
    parser = argparse.ArgumentParser(description='SQL complexity analysis using sqlglot')
    parser.add_argument('path', help='Path to comparison JSON file')
    parser.add_argument('--output', '-o', help='Output JSON file')
    args = parser.parse_args()

    results = analyze_comparison_file(args.path)
    print_analysis(results)

    if args.output:
        # Convert for JSON serialization
        output = {
            'problems': results['problems'],
            'summary': {
                'total_problems': results['summary']['total_problems'],
                'parse_errors': results['summary']['parse_errors'],
                'pattern_counts': dict(results['summary']['pattern_counts']),
                'by_iteration': {str(k): dict(v) for k, v in results['summary']['by_iteration'].items()},
                'by_model': {k: dict(v) for k, v in results['summary']['by_model'].items()},
                'complexity_distribution': results['summary']['complexity_distribution'],
            },
        }
        with open(args.output, 'w') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\nAnalysis saved to: {args.output}")


if __name__ == '__main__':
    main()
