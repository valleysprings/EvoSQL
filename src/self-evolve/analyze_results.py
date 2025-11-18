"""
Analyze and compare results from self-evolve experiments.

Usage:
    python src/self-evolve/analyze_results.py --input results/self-evolve-ablation

This will:
1. Load metrics.jsonl from each experiment
2. Plot learning curves
3. Print comparison table
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List
import pandas as pd
import matplotlib.pyplot as plt


def load_metrics(metrics_file: str) -> List[Dict]:
    """Load metrics from jsonl file."""
    metrics = []
    with open(metrics_file, 'r') as f:
        for line in f:
            metrics.append(json.loads(line))
    return metrics


def plot_learning_curves(all_metrics: Dict[str, List[Dict]], output_file: str):
    """Plot learning curves for all experiments."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for exp_name, metrics in all_metrics.items():
        iterations = [m['iteration'] for m in metrics]
        mean_accs = [m['mean_acc'] for m in metrics]
        pass_at_ks = [m['pass_at_k'] for m in metrics]

        axes[0].plot(iterations, mean_accs, marker='o', label=exp_name)
        axes[1].plot(iterations, pass_at_ks, marker='s', label=exp_name)

    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Mean Accuracy')
    axes[0].set_title('Mean Accuracy vs Iteration')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Pass@K')
    axes[1].set_title('Pass@K vs Iteration')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Learning curves saved to: {output_file}")


def print_comparison_table(all_metrics: Dict[str, List[Dict]]):
    """Print comparison table for final iteration."""
    rows = []
    for exp_name, metrics in all_metrics.items():
        if not metrics:
            continue

        final_metrics = metrics[-1]
        row = {
            'Experiment': exp_name,
            'Context Window': final_metrics.get('context_window', 'N/A'),
            'Final Iter': final_metrics['iteration'],
            'Mean Acc': f"{final_metrics['mean_acc']:.4f}",
            'Pass@K': f"{final_metrics['pass_at_k']:.4f}",
            'K': final_metrics.get('K', 'N/A'),
            'M': final_metrics.get('M', 'N/A'),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values('Mean Acc', ascending=False)

    print("\n" + "="*80)
    print("FINAL RESULTS COMPARISON")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80 + "\n")


def print_improvement_analysis(all_metrics: Dict[str, List[Dict]]):
    """Analyze improvement from first to last iteration."""
    print("\n" + "="*80)
    print("IMPROVEMENT ANALYSIS")
    print("="*80)

    for exp_name, metrics in all_metrics.items():
        if len(metrics) < 2:
            continue

        first = metrics[0]
        last = metrics[-1]

        mean_acc_improvement = (last['mean_acc'] - first['mean_acc']) / first['mean_acc'] * 100
        pass_at_k_improvement = (last['pass_at_k'] - first['pass_at_k']) / first['pass_at_k'] * 100

        print(f"\n{exp_name}:")
        print(f"  Mean Acc: {first['mean_acc']:.4f} → {last['mean_acc']:.4f} ({mean_acc_improvement:+.2f}%)")
        print(f"  Pass@K:   {first['pass_at_k']:.4f} → {last['pass_at_k']:.4f} ({pass_at_k_improvement:+.2f}%)")

    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Analyze self-evolve results")
    parser.add_argument("--input", type=str, required=True,
                       help="Input directory containing experiment results")
    parser.add_argument("--output", type=str, default=None,
                       help="Output file for plots (default: INPUT/comparison.png)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    if not input_dir.exists():
        print(f"Error: Input directory does not exist: {input_dir}")
        return

    # Find all experiment directories
    all_metrics = {}
    for exp_dir in input_dir.iterdir():
        if not exp_dir.is_dir():
            continue

        metrics_file = exp_dir / 'metrics.jsonl'
        if not metrics_file.exists():
            print(f"Warning: No metrics.jsonl found in {exp_dir}")
            continue

        exp_name = exp_dir.name
        metrics = load_metrics(metrics_file)
        all_metrics[exp_name] = metrics
        print(f"Loaded {len(metrics)} iterations from: {exp_name}")

    if not all_metrics:
        print("Error: No valid experiments found")
        return

    # Generate plots
    if args.output is None:
        output_file = input_dir / 'comparison.png'
    else:
        output_file = Path(args.output)

    try:
        plot_learning_curves(all_metrics, str(output_file))
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")
        print("(Make sure matplotlib is installed: pip install matplotlib)")

    # Print comparison tables
    print_comparison_table(all_metrics)
    print_improvement_analysis(all_metrics)


if __name__ == "__main__":
    main()
