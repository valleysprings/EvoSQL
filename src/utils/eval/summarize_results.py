"""
Summarize grid search results from eval_tmp CSVs.

Usage:
    python src/utils/eval/summarize_results.py \
        --eval-dir eval_tmp/full \
        --methods self-evolve_exec co-evolve \
        --models qwen2.5-coder-3b qwen2.5-coder-7b qwen3-4b sql-r1-7b \
        --datasets bird spider-dev spider-test \
        --T 3 --M 4 --K 16
"""

import os
import csv
import argparse
from typing import List, Dict, Optional


def load_csv_row(
    eval_dir: str,
    method: str,
    model: str,
    dataset: str,
    mode: str,
    T: int,
    M: int,
    K: int,
) -> Optional[Dict[str, str]]:
    """Load a single row from grid_search_results CSV."""
    csv_path = os.path.join(
        eval_dir, method, model, "origin", dataset,
        f"grid_search_results_{mode}.csv",
    )
    if not os.path.exists(csv_path):
        return None

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (
                int(row.get("M", -1)) == M
                and int(row.get("T", -1)) == T
                and int(row.get("K", -1)) == K
            ):
                return row
    return None


def fmt(value: str, decimals: int = 4) -> str:
    """Format a metric value."""
    if value is None or value == "N/A":
        return "-"
    try:
        return f"{float(value) * 100:.{decimals}f}"
    except (ValueError, TypeError):
        return str(value)


def print_table(
    title: str,
    methods: List[str],
    models: List[str],
    datasets: List[str],
    mode: str,
    T: int,
    M: int,
    K: int,
    eval_dir: str,
    metrics: List[str] = None,
):
    """Print a formatted results table."""
    if metrics is None:
        metrics = ["greedy", f"pass@{K}"]

    print(f"\n{'=' * 80}")
    print(f"  {title}")
    print(f"  T={T}, M={M}, K={K}, mode={mode}")
    print(f"{'=' * 80}")

    # Header
    header = f"{'Method':<20} {'Model':<20}"
    for ds in datasets:
        for m in metrics:
            header += f" {ds}/{m:>8}"
    print(header)
    print("-" * len(header))

    for method in methods:
        for model in models:
            row_str = f"{method:<20} {model:<20}"
            for ds in datasets:
                data = load_csv_row(eval_dir, method, model, ds, mode, T, M, K)
                for m in metrics:
                    if data and m in data:
                        row_str += f" {fmt(data[m]):>10}"
                    else:
                        row_str += f" {'-':>10}"
            print(row_str)

    print()


def main():
    parser = argparse.ArgumentParser(description="Summarize grid search results")
    parser.add_argument("--eval-dir", default="eval_tmp/full", help="Eval output directory")
    parser.add_argument("--methods", nargs="+", default=["self-evolve_exec", "co-evolve"])
    parser.add_argument("--models", nargs="+", default=["qwen2.5-coder-3b", "qwen2.5-coder-7b", "qwen3-4b", "sql-r1-7b"])
    parser.add_argument("--datasets", nargs="+", default=["bird", "spider-dev", "spider-test"])
    parser.add_argument("--T", type=int, default=3)
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--K", type=int, default=16)
    args = parser.parse_args()

    for mode in ["strict", "permute"]:
        title = f"Results - {'Strict' if mode == 'strict' else 'Permute'}"
        print_table(
            title=title,
            methods=args.methods,
            models=args.models,
            datasets=args.datasets,
            mode=mode,
            T=args.T,
            M=args.M,
            K=args.K,
            eval_dir=args.eval_dir,
        )


if __name__ == "__main__":
    main()
