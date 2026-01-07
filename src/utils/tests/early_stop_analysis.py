"""
Early Stop Analysis for TTS² Self-Evolve.

Analyzes:
1. Critic accuracy (high confidence but wrong)
2. Target distribution
3. Early stop frequency (per question / global)
4. Consistency bonus distribution

Usage:
    # Single analysis
    python -m utils.tests.early_stop_analysis --exp-dir <path> --M 1 --T 4

    # Batch analysis (only analyzes final checkpoint at max_T)
    python -m utils.tests.early_stop_analysis --base-dir <path> \
        --models qwen3-4b qwen3-30b \
        --datasets bird spider-dev \
        --M-values 1 2 4 \
        --max-T 4 \
        --method lineage
"""

import pickle
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any, Optional


def load_checkpoint(ckpt_path: str) -> List[Dict]:
    """Load checkpoint file."""
    with open(ckpt_path, 'rb') as f:
        return pickle.load(f)


def analyze_critic_accuracy(problems: List[Dict]) -> Dict:
    """Analyze Critic accuracy - high/low confidence vs actual correctness."""
    stats = {
        'total_candidates': 0,
        'high_conf_total': 0,      # confidence >= 8
        'high_conf_wrong': 0,      # high conf but no result
        'low_conf_total': 0,       # confidence <= 3
        'low_conf_correct': 0,     # low conf but has result
        'conf_distribution': Counter(),
        'none_target_total': 0,
        'none_target_wrong': 0,
    }

    for prob in problems:
        pool = prob.get('pool')
        if pool is None:
            continue
        candidates = pool.candidates if hasattr(pool, 'candidates') else []

        for cand in candidates:
            stats['total_candidates'] += 1
            conf = cand.get('confidence', 0)
            stats['conf_distribution'][int(conf)] += 1

            has_result = cand.get('exec_info', {}).get('has_result', False)

            if conf >= 8:
                stats['high_conf_total'] += 1
                if not has_result:
                    stats['high_conf_wrong'] += 1

            if conf <= 3:
                stats['low_conf_total'] += 1
                if has_result:
                    stats['low_conf_correct'] += 1

            if cand.get('next_target') == 'NONE':
                stats['none_target_total'] += 1
                if not has_result:
                    stats['none_target_wrong'] += 1

    return stats


def analyze_early_stop(problems: List[Dict]) -> Dict:
    """Analyze early stop frequency and reasons."""
    stats = {
        'total_problems': len(problems),
        'early_stopped': 0,
        'not_stopped': 0,
        'stop_reasons': Counter(),
        'candidate_stop_reasons': Counter(),
    }

    for prob in problems:
        if prob.get('early_stop', False):
            stats['early_stopped'] += 1
            reason = prob.get('early_stop_reason', 'unknown')
            stats['stop_reasons'][reason] += 1
        else:
            stats['not_stopped'] += 1

        pool = prob.get('pool')
        if pool is None:
            continue
        candidates = pool.candidates if hasattr(pool, 'candidates') else []
        for cand in candidates:
            if cand.get('mutation_stopped', False):
                reason = cand.get('stop_reason', 'unknown')
                stats['candidate_stop_reasons'][reason] += 1

    return stats


def analyze_consistency_bonus(problems: List[Dict]) -> Dict:
    """Analyze consistency bonus distribution."""
    stats = {
        'bonus_distribution': Counter(),
        'low_conf_high_bonus': 0,  # conf<5, bonus>=2
        'high_conf_low_bonus': 0,  # conf>=8, bonus<1
    }

    for prob in problems:
        pool = prob.get('pool')
        if pool is None:
            continue
        candidates = pool.candidates if hasattr(pool, 'candidates') else []

        for cand in candidates:
            bonus = cand.get('consistency_bonus', 0)
            conf = cand.get('confidence', 0)
            bonus_bin = int(bonus * 2) / 2
            stats['bonus_distribution'][bonus_bin] += 1

            if conf <= 3 and bonus >= 2:
                stats['low_conf_high_bonus'] += 1
            if conf >= 8 and bonus < 1:
                stats['high_conf_low_bonus'] += 1

    return stats


def analyze_checkpoint(ckpt_path: str) -> Dict:
    """Full analysis of a checkpoint file."""
    problems = load_checkpoint(ckpt_path)
    return {
        'n_problems': len(problems),
        'critic': analyze_critic_accuracy(problems),
        'early_stop': analyze_early_stop(problems),
        'consistency': analyze_consistency_bonus(problems),
    }


def print_report(results: Dict):
    """Print formatted analysis report."""
    critic = results['critic']
    early = results['early_stop']
    cons = results['consistency']

    print("\n" + "="*60)
    print("CRITIC ACCURACY")
    print("="*60)
    print(f"Total candidates: {critic['total_candidates']}")

    if critic['high_conf_total'] > 0:
        rate = critic['high_conf_wrong'] / critic['high_conf_total'] * 100
        print(f"High conf (>=8): {critic['high_conf_total']}, wrong: {critic['high_conf_wrong']} ({rate:.1f}%)")

    if critic['low_conf_total'] > 0:
        rate = critic['low_conf_correct'] / critic['low_conf_total'] * 100
        print(f"Low conf (<5): {critic['low_conf_total']}, correct: {critic['low_conf_correct']} ({rate:.1f}%)")

    print("\n" + "="*60)
    print("EARLY STOP")
    print("="*60)
    pct = early['early_stopped'] / early['total_problems'] * 100
    print(f"Problems: {early['total_problems']}, stopped: {early['early_stopped']} ({pct:.1f}%)")

    print("\n" + "="*60)
    print("CONSISTENCY BONUS")
    print("="*60)
    print(f"Low conf + high bonus: {cons['low_conf_high_bonus']}")
    print(f"High conf + low bonus: {cons['high_conf_low_bonus']}")


def format_report(results: Dict, model: str, dataset: str, M: int, T: int) -> str:
    """Format analysis report as string."""
    critic = results['critic']
    early = results['early_stop']
    cons = results['consistency']

    lines = []
    lines.append(f"Model: {model}, Dataset: {dataset}, M={M}, T={T}")
    lines.append("="*60)

    # Critic
    lines.append(f"Total candidates: {critic['total_candidates']}")
    if critic['high_conf_total'] > 0:
        rate = critic['high_conf_wrong'] / critic['high_conf_total'] * 100
        lines.append(f"High conf (>=8): {critic['high_conf_total']}, wrong: {critic['high_conf_wrong']} ({rate:.1f}%)")
    if critic['low_conf_total'] > 0:
        rate = critic['low_conf_correct'] / critic['low_conf_total'] * 100
        lines.append(f"Low conf (<5): {critic['low_conf_total']}, correct: {critic['low_conf_correct']} ({rate:.1f}%)")

    # Early stop
    pct = early['early_stopped'] / early['total_problems'] * 100 if early['total_problems'] > 0 else 0
    lines.append(f"Early stopped: {early['early_stopped']}/{early['total_problems']} ({pct:.1f}%)")

    # Consistency
    lines.append(f"Low conf + high bonus: {cons['low_conf_high_bonus']}")
    lines.append(f"High conf + low bonus: {cons['high_conf_low_bonus']}")
    lines.append("")

    return "\n".join(lines)


def run_batch_analysis(
    base_dir: str,
    output_dir: str,
    models: List[str],
    datasets: List[str],
    M_values: List[int] = [1, 2, 4],
    max_T: int = 4,
    method: str = 'lineage',
):
    """Run batch analysis and save results. Only analyzes the final checkpoint (max_T)."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    all_results = []

    for model in models:
        for dataset in datasets:
            for M in M_values:
                ckpt_dir = Path(base_dir) / method / model / 'origin' / dataset / f'M{M}' / 'checkpoints'
                ckpt_file = ckpt_dir / f'iter_{max_T - 1}.pkl'  # T=4 -> iter_3.pkl

                if not ckpt_file.exists():
                    continue

                print(f"Analyzing {model}/{dataset}/M{M}/T{max_T}...")

                try:
                    results = analyze_checkpoint(str(ckpt_file))
                    report = format_report(results, model, dataset, M, max_T)
                    all_results.append(report)
                except Exception as e:
                    print(f"  Error: {e}")

    # Save combined report
    output_file = Path(output_dir) / f'{method}_analysis.txt'
    with open(output_file, 'w') as f:
        f.write("\n".join(all_results))
    print(f"Saved to {output_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Early Stop Analysis")
    # Single mode
    parser.add_argument("--exp-dir", type=str, help="Single experiment directory (for single analysis)")
    parser.add_argument("--M", type=int, default=1, help="M value (for single analysis)")
    parser.add_argument("--T", type=int, default=None, help="T value (for single analysis, default: last checkpoint)")
    # Batch mode
    parser.add_argument("--base-dir", type=str, help="Base directory for batch analysis")
    parser.add_argument("--models", type=str, nargs="+", default=["qwen3-4b", "qwen3-30b"], help="Models to analyze")
    parser.add_argument("--datasets", type=str, nargs="+", default=["bird", "spider-dev"], help="Datasets to analyze")
    parser.add_argument("--M-values", type=int, nargs="+", default=[1, 2, 4], help="M values to analyze")
    parser.add_argument("--max-T", type=int, default=4, help="Max T value (final checkpoint to analyze)")
    parser.add_argument("--method", type=str, default="lineage", help="Method name")
    # Output
    parser.add_argument("--output-dir", type=str, default="logs/analysis/earlystop", help="Output directory")
    args = parser.parse_args()

    if args.base_dir:
        # Batch analysis mode
        run_batch_analysis(
            base_dir=args.base_dir,
            output_dir=args.output_dir,
            models=args.models,
            datasets=args.datasets,
            M_values=args.M_values,
            max_T=args.max_T,
            method=args.method,
        )
    elif args.exp_dir:
        # Single checkpoint analysis
        ckpt_path = Path(args.exp_dir) / f'M{args.M}' / 'checkpoints'

        if args.T is not None:
            ckpt_file = ckpt_path / f'iter_{args.T - 1}.pkl'
        else:
            ckpt_files = sorted(ckpt_path.glob('iter_*.pkl')) if ckpt_path.exists() else []
            ckpt_file = ckpt_files[-1] if ckpt_files else None

        if ckpt_file and Path(ckpt_file).exists():
            results = analyze_checkpoint(str(ckpt_file))
            print_report(results)
        else:
            print(f"No checkpoint found in {ckpt_path}")
    else:
        parser.print_help()
        print("\nError: Either --exp-dir (single) or --base-dir (batch) is required.")
