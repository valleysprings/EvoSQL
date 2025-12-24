"""
Evaluation Utilities.

Provides common functions for evaluating candidates.
"""

from typing import List, Dict, Any, Callable
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm


def evaluate_candidates(
    candidates: List[str],
    ground_truth: Dict,
    evaluator_fn: Callable,
) -> Dict[str, Any]:
    """
    Evaluate K candidates against ground truth.

    Args:
        candidates: List of candidate solutions
        ground_truth: Ground truth dict
        evaluator_fn: Function to compute score (cand, gt, continuous) -> bool

    Returns:
        Dict with evaluation metrics:
            - pred_accuracies: list of 0/1 for each candidate
            - mean_acc: average accuracy
            - pass_at_k: 1.0 if any candidate is correct
    """
    correct_bools = [evaluator_fn(cand, ground_truth, continuous=False) for cand in candidates]

    mean_acc = float(sum(correct_bools) / max(1, len(correct_bools)))
    pass_at_k = float(1.0 if any(correct_bools) else 0.0)

    return {
        "pred_accuracies": [int(b) for b in correct_bools],
        "mean_acc": mean_acc,
        "pass_at_k": pass_at_k,
    }


def evaluate_iteration(
    problems: List[Dict],
    evaluator_fn: Callable,
    num_workers: int = 48,
) -> Dict[str, float]:
    """
    Evaluate all problems for current iteration.

    Args:
        problems: List of problems with candidates
        evaluator_fn: Evaluation function
        num_workers: Number of parallel workers

    Returns:
        Aggregated metrics:
            - mean_acc: average accuracy across all problems
            - pass_at_k: average pass@k across all problems
            - n_samples: number of problems evaluated
    """
    mean_accs = []
    pass_at_ks = []

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        for problem in problems:
            candidates = problem.get('candidates', [])
            ground_truth = problem['ground_truth']
            futures.append(
                executor.submit(evaluate_candidates, candidates, ground_truth, evaluator_fn)
            )

        for future in tqdm(futures, desc="Evaluating"):
            result = future.result()
            mean_accs.append(result['mean_acc'])
            pass_at_ks.append(result['pass_at_k'])

    return {
        "mean_acc": sum(mean_accs) / max(1, len(mean_accs)),
        "pass_at_k": sum(pass_at_ks) / max(1, len(pass_at_ks)),
        "n_samples": len(mean_accs),
    }
