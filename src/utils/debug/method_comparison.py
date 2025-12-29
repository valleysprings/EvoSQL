"""
Method Comparison: Lineage vs Iteration.

Compares performance across different methods, models, and datasets.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional


def load_results(result_path: str) -> Dict:
    """Load evaluation results JSON."""
    with open(result_path, 'r') as f:
        return json.load(f)


def get_accuracy(results: List[Dict]) -> float:
    """Calculate accuracy from results list."""
    if not results:
        return 0.0
    correct = sum(1 for r in results if r.get('correct', False))
    return correct / len(results) * 100


def compare_methods(
    base_dir: str,
    models: List[str],
    datasets: List[str],
    methods: List[str] = ['iteration', 'lineage'],
    M_values: List[int] = [1, 2, 4],
) -> Dict:
    """
    Compare methods across models and datasets.

    Args:
        base_dir: Base directory for results
        models: List of model names
        datasets: List of dataset names
        methods: Methods to compare
        M_values: M values to compare

    Returns:
        Comparison results dict
    """
    results = {}

    for model in models:
        results[model] = {}
        for dataset in datasets:
            results[model][dataset] = {}
            for method in methods:
                results[model][dataset][method] = {}
                for M in M_values:
                    path = Path(base_dir) / method / model / 'origin' / dataset
                    result_file = path / f'M{M}' / f'{dataset}_self_evolve_results.json'

                    if result_file.exists():
                        data = load_results(str(result_file))
                        acc = get_accuracy(data)
                        results[model][dataset][method][f'M{M}'] = acc
                    else:
                        results[model][dataset][method][f'M{M}'] = None

    return results


def format_comparison_table(
    results: Dict,
    models: List[str],
    datasets: List[str],
    M: int,
    T: int = 4,
) -> str:
    """Format comparison as table string."""
    lines = []
    lines.append("="*120)
    lines.append(f"ITERATION vs LINEAGE (M={M}, T={T})")
    lines.append("="*120)
    lines.append("")

    # Header
    header = f"{'Model':<15} |"
    for ds in datasets:
        header += f" {ds.upper():<28} |"
    lines.append(header)

    subheader = f"{'':15} |"
    for ds in datasets:
        subheader += f" {'Iter':<8} {'Lin':<8} {'Δ':<10} |"
    lines.append(subheader)
    lines.append("-"*120)

    # Data rows
    for model in models:
        row = f"{model:<15} |"
        for ds in datasets:
            iter_acc = results.get(model, {}).get(ds, {}).get('iteration', {}).get(f'M{M}')
            lin_acc = results.get(model, {}).get(ds, {}).get('lineage', {}).get(f'M{M}')

            if iter_acc is not None and lin_acc is not None:
                delta = lin_acc - iter_acc
                delta_str = f"+{delta:.2f}" if delta >= 0 else f"{delta:.2f}"
                row += f" {iter_acc:<8.2f} {lin_acc:<8.2f} {delta_str:<10} |"
            else:
                row += f" {'N/A':<8} {'N/A':<8} {'N/A':<10} |"
        lines.append(row)

    lines.append("="*120)
    lines.append("")
    return "\n".join(lines)


def run_comparison(
    base_dir: str,
    output_dir: str,
    models: List[str],
    datasets: List[str],
    M_values: List[int] = [1, 2, 4],
    T_values: List[int] = [1, 2, 3, 4],
):
    """Run comparison and save results."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = compare_methods(base_dir, models, datasets, M_values=M_values)

    # Generate tables for each M and T
    for M in M_values:
        output_file = Path(output_dir) / f'M{M}.txt'
        with open(output_file, 'w') as f:
            for T in T_values:
                table = format_comparison_table(results, models, datasets, M, T)
                f.write(table)
        print(f"Saved {output_file}")

    # Generate tables for each T (all M values)
    for T in T_values:
        output_file = Path(output_dir) / f'T{T}.txt'
        with open(output_file, 'w') as f:
            for M in M_values:
                table = format_comparison_table(results, models, datasets, M, T)
                f.write(table)
        print(f"Saved {output_file}")
