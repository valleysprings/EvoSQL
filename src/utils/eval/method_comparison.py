"""
Method Comparison: Co-Evolve vs Self-Evolve.

Compares performance across different methods, models, and datasets.

Usage:
    python -m utils.tests.method_comparison --base-dir <path> --output-dir <path>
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


def resolve_result_file(path: Path, dataset: str, M: int) -> Path:
    """Resolve result file for a given dataset/M, supporting unified and legacy names."""
    m_dir = path / f'M{M}'
    unified_file = m_dir / f'{dataset}_results.json'
    legacy_file = m_dir / f'{dataset}_self_evolve_results.json'
    return unified_file if unified_file.exists() or not legacy_file.exists() else legacy_file


def compare_methods(
    base_dir: str,
    models: List[str],
    datasets: List[str],
    methods: List[str] = ['self-evolve', 'co-evolve'],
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
                    result_file = resolve_result_file(path, dataset, M)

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
    lines.append(f"SELF-EVOLVE vs CO-EVOLVE (M={M}, T={T})")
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
            iter_acc = results.get(model, {}).get(ds, {}).get('self-evolve', {}).get(f'M{M}')
            lin_acc = results.get(model, {}).get(ds, {}).get('co-evolve', {}).get(f'M{M}')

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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Method Comparison: Co-Evolve vs Self-Evolve")
    parser.add_argument("--base-dir", type=str, required=True, help="Base directory for results")
    parser.add_argument("--output-dir", type=str, default="logs/analysis/comparison", help="Output directory")
    parser.add_argument("--models", type=str, nargs="+", default=["qwen3-4b", "qwen3-30b"], help="Models to compare")
    parser.add_argument("--datasets", type=str, nargs="+", default=["bird", "spider-dev"], help="Datasets to compare")
    parser.add_argument("--M-values", type=int, nargs="+", default=[1, 2, 4], help="M values to compare")
    parser.add_argument("--T-values", type=int, nargs="+", default=[1, 2, 3, 4], help="T values to compare")
    args = parser.parse_args()

    run_comparison(
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        models=args.models,
        datasets=args.datasets,
        M_values=args.M_values,
        T_values=args.T_values,
    )
