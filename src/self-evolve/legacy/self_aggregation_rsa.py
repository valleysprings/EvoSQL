"""
Self-Evolve with Self-Aggregation

This module implements an improved self-aggregation strategy:
- Generate K rollouts per iteration (using vLLM's n parameter)
- Uniformly sample M rollouts for next iteration
- Iterate T times
- Configurable context window (Markovian or multi-step memory)

Comparison to original eval_code.py:
- Original: population个独立采样 -> population个新候选 (Markovian, 只保留最新一轮)
- This: K个rollouts -> sample M个 -> 继续迭代 (可配置记忆长度)
"""

import sys
import os

# Add src to path for config import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Any, Optional
import argparse
import json
import re
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle

from config import create_llm


def aggregate_prompt(question: str, candidate_answers: List[str], task_type: str = "code") -> str:
    """
    Build aggregation prompt from question and candidate solutions.

    Args:
        question: Original problem statement
        candidate_answers: List of candidate solutions
        task_type: "code" for code generation, "sql" for SQL generation
    """
    parts = []

    if task_type == "sql":
        parts.append(
            "You are a data science expert. Below, you are provided with a database schema and a natural language question. "
            "You are also given several candidate SQL queries that attempt to answer the question. "
            "Some candidates may be incorrect or contain errors. "
            "Carefully analyze each candidate, identify their strengths and weaknesses, and aggregate the useful ideas "
            "to produce a single, high-quality SQL query. "
            "If candidates disagree, reason about which approach is correct based on the database schema and question requirements."
        )
        parts.append("\n" + question.strip() + "\n")
        parts.append("\nCandidate SQL queries (may contain mistakes):\n")
        for i, ans in enumerate(candidate_answers, 1):
            ans_str = (ans or "").strip()
            parts.append(f"---- Candidate {i} ----\n{ans_str}\n")
        parts.append(
            "\nInstructions:\n"
            "- Analyze each candidate carefully\n"
            "- Identify common patterns and differences\n"
            "- Consider which approach best matches the question requirements\n"
            "- Generate an improved SQL query that combines the best ideas\n"
            "- Make sure to follow the output format with ```sql ``` tags\n"
            "\nNow provide an improved and correct SQL query with your reasoning."
        )
    else:
        # Original code generation prompt
        parts.append(
            "You are given a python code implementation problem and several candidate code blocks with their reasoning. "
            "Some candidates may be incorrect or contain errors. "
            "Aggregate the useful ideas and produce a single, high-quality solution. "
            "Reason carefully; if candidates disagree, choose the correct path."
        )
        parts.append(question.strip() + "\n")
        parts.append("Candidate solutions (may contain mistakes):\n")
        for i, ans in enumerate(candidate_answers, 1):
            ans_str = (ans or "").strip()
            parts.append(f"---- Solution {i} ----\n{ans_str}\n")
        parts.append(
            "\nNow provide an improved and correct solution along with its reasoning."
        )

    return "\n".join(parts)


def make_chat_message(question: str) -> List[Dict]:
    """Create chat message format."""
    return [{"role": "user", "content": question}]


def make_chat_prompt(tokenizer: AutoTokenizer, messages: List[Dict]) -> str:
    """Apply chat template."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def render_chat_template(tokenizer: AutoTokenizer, prompt: str) -> str:
    """Render a single prompt as chat template."""
    chat_message = make_chat_message(prompt)
    return make_chat_prompt(tokenizer, chat_message)


def build_prompt(
    tokenizer: AutoTokenizer,
    question: str,
    candidate_answers: Optional[List[str]],
    instruction: str = None,
    task_type: str = "code"
) -> str:
    """
    Build final prompt for generation.

    Args:
        tokenizer: Tokenizer with chat template
        question: Original problem statement
        candidate_answers: List of candidate solutions to aggregate (None for first iteration)
        instruction: Additional instruction to append
        task_type: "code" or "sql"
    """
    if candidate_answers is not None and len(candidate_answers) > 0:
        prompt = aggregate_prompt(question, candidate_answers, task_type=task_type)
    else:
        prompt = question

    if instruction:
        prompt += '\n\n' + instruction

    return render_chat_template(tokenizer, prompt)


def uniform_sample(candidates: List[str], M: int, seed: Optional[int] = None) -> List[str]:
    """
    Uniformly sample M candidates from the pool.

    Args:
        candidates: Pool of candidate solutions
        M: Number of candidates to sample
        seed: Random seed for reproducibility

    Returns:
        List of M sampled candidates
    """
    if seed is not None:
        random.seed(seed)

    if len(candidates) <= M:
        return candidates

    return random.sample(candidates, M)


def manage_context_window(
    history: List[List[str]],
    new_candidates: List[str],
    context_window: int
) -> List[List[str]]:
    """
    Manage context window for candidate history.

    Args:
        history: List of candidate pools from previous iterations
        new_candidates: New candidates to add
        context_window: Number of previous iterations to keep
                       - 1: Markovian (only current iteration)
                       - >1: Keep last N iterations
                       - -1: Keep all history

    Returns:
        Updated history
    """
    if context_window == 1:
        # Markovian: only keep current
        return [new_candidates]
    elif context_window == -1:
        # Keep all history
        return history + [new_candidates]
    else:
        # Keep last N iterations
        updated = history + [new_candidates]
        return updated[-context_window:]


def flatten_candidates(history: List[List[str]]) -> List[str]:
    """Flatten all candidates from history into a single pool."""
    all_candidates = []
    for candidates in history:
        all_candidates.extend(candidates)
    return all_candidates


def self_evolve_iteration(
    llm: LLM,
    tokenizer: AutoTokenizer,
    problems: List[Dict],
    K: int,
    M: int,
    temperature: float,
    max_tokens: int,
    context_window: int,
    iteration: int,
    task_type: str = "code",
    seed: Optional[int] = None,
) -> List[Dict]:
    """
    Single iteration of self-evolve.

    Args:
        llm: vLLM model
        tokenizer: Tokenizer
        problems: List of problem dicts with 'orig_prompt', 'instruction', 'candidate_history'
        K: Number of rollouts to generate per problem
        M: Number of candidates to sample for aggregation
        temperature: Sampling temperature
        max_tokens: Max tokens per generation
        context_window: Context window size for history
        iteration: Current iteration number
        task_type: "code" or "sql"
        seed: Random seed

    Returns:
        Updated problems with new candidates
    """
    requests = []

    for problem in problems:
        question = problem['orig_prompt']
        instruction = problem.get('instruction', '')
        candidate_history = problem.get('candidate_history', [])

        # Flatten all candidates from history
        all_candidates = flatten_candidates(candidate_history) if candidate_history else None

        # Sample M candidates for aggregation (if we have candidates)
        if all_candidates and len(all_candidates) > 0:
            sampled_candidates = uniform_sample(all_candidates, M, seed=seed)
        else:
            sampled_candidates = None

        # Build prompt
        prompt = build_prompt(tokenizer, question, sampled_candidates, instruction, task_type=task_type)
        requests.append(prompt)

    # Generate K rollouts per problem using vLLM's n parameter
    sampling_params = SamplingParams(
        n=K,
        temperature=temperature,
        max_tokens=max_tokens
    )

    if iteration == 0:
        print("\n=== First prompt example ===")
        print(requests[0])
        print("=" * 50)

    # Generate
    outputs = llm.generate(requests, sampling_params)

    # Extract K responses per problem
    all_responses = []
    for output in outputs:
        # Each output has K generations
        responses = [o.text for o in output.outputs]
        all_responses.append(responses)

    if iteration == 0:
        print("\n=== First response example ===")
        print(all_responses[0][0])
        print("=" * 50)

    # Update problems with new candidates
    for problem, responses in zip(problems, all_responses):
        # Manage context window
        old_history = problem.get('candidate_history', [])
        new_history = manage_context_window(old_history, responses, context_window)
        problem['candidate_history'] = new_history
        # Also keep current candidates for compatibility
        problem['candidates'] = responses

    return problems


def load_latest_checkpoint(checkpoint_dir: str):
    """Load the latest iteration checkpoint."""
    checkpoint_dir = Path(checkpoint_dir)

    pattern = re.compile(r"iter_(\d+)\.pkl$")
    max_iter = -1
    latest_file = None

    if not checkpoint_dir.exists():
        return None, -1

    for file in checkpoint_dir.iterdir():
        if file.is_file():
            match = pattern.match(file.name)
            if match:
                i = int(match.group(1))
                if i > max_iter:
                    max_iter = i
                    latest_file = file

    if latest_file is None:
        return None, -1

    with open(latest_file, "rb") as f:
        data = pickle.load(f)

    print(f"Loaded checkpoint from {latest_file} (iteration {max_iter})")
    return data, max_iter


def save_checkpoint(problems: List[Dict], checkpoint_dir: str, iteration: int):
    """Save checkpoint for current iteration."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_file = checkpoint_dir / f"iter_{iteration}.pkl"
    with open(checkpoint_file, "wb") as f:
        pickle.dump(problems, f)

    print(f"Saved checkpoint to {checkpoint_file}")


def evaluate_candidates(
    candidates: List[str],
    ground_truth: Dict,
    evaluator_fn,
) -> Dict[str, Any]:
    """
    Evaluate K candidates against ground truth.

    Args:
        candidates: List of candidate solutions
        ground_truth: Ground truth dict
        evaluator_fn: Function to compute score (e.g., compute_score from rewards.code)

    Returns:
        Dict with evaluation metrics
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
    evaluator_fn,
    num_workers: int = 48,
) -> Dict[str, float]:
    """
    Evaluate all problems for current iteration.

    Args:
        problems: List of problems with candidates
        evaluator_fn: Evaluation function
        num_workers: Number of parallel workers

    Returns:
        Aggregated metrics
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


def self_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    K: int = 8,
    M: int = 4,
    T: int = 5,
    context_window: int = 1,
    temperature: float = 1.0,
    max_tokens: int = 8192,
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    task_type: str = "code",
    evaluator_fn = None,
    resume: bool = False,
    **dataset_kwargs
):
    """
    Main self-evolve loop.

    Args:
        model_name: HuggingFace model path
        dataset_loader: Function to load dataset
        output_dir: Output directory for results
        K: Number of rollouts to generate per iteration
        M: Number of candidates to sample for aggregation
        T: Number of iterations
        context_window: Context window size
                       - 1: Markovian (only current iteration)
                       - >1: Keep last N iterations
                       - -1: Keep all history
        temperature: Sampling temperature
        max_tokens: Max tokens per generation
        tp_size: Tensor parallel size
        dtype: Model dtype
        seed: Random seed
        task_type: "code" for code generation, "sql" for SQL generation
        evaluator_fn: Evaluation function (e.g., compute_score)
        resume: Whether to resume from checkpoint
        **dataset_kwargs: Additional kwargs for dataset loader
    """
    # Setup
    random.seed(seed)
    np.random.seed(seed)

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    llm = create_llm(
        model_name=model_name,
        tp_size=tp_size,
        dtype=dtype,
        seed=seed
    )

    # Load dataset
    print(f"Loading dataset...")
    dataset = dataset_loader(**dataset_kwargs)

    # Initialize problems
    problems = [
        {
            'orig_prompt': row['prompt'],
            'ground_truth': row['ground_truth'],
            'instruction': row.get('instruction', ''),
            'candidate_history': [],
            'candidates': [],
        }
        for row in dataset
    ]

    # Setup output
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    metrics_file = os.path.join(output_dir, 'metrics.jsonl')

    # Resume logic
    start_iter = 0
    if resume:
        loaded_problems, last_iter = load_latest_checkpoint(checkpoint_dir)
        if loaded_problems is not None:
            problems = loaded_problems
            start_iter = last_iter + 1
            print(f"Resuming from iteration {start_iter}")

    # Main loop
    print(f"\n{'='*60}")
    print(f"Self-Evolve Configuration:")
    print(f"  K (rollouts per iteration): {K}")
    print(f"  M (samples for aggregation): {M}")
    print(f"  T (total iterations): {T}")
    print(f"  Context window: {context_window} ({'Markovian' if context_window == 1 else 'Multi-step' if context_window > 1 else 'Full history'})")
    print(f"  Temperature: {temperature}")
    print(f"  Max tokens: {max_tokens}")
    print(f"{'='*60}\n")

    for iteration in range(start_iter, T):
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}/{T-1}")
        print(f"{'='*60}")

        # Generate candidates
        problems = self_evolve_iteration(
            llm=llm,
            tokenizer=tokenizer,
            problems=problems,
            K=K,
            M=M,
            temperature=temperature,
            max_tokens=max_tokens,
            context_window=context_window,
            iteration=iteration,
            task_type=task_type,
            seed=seed + iteration,  # Different seed per iteration
        )

        # Save checkpoint
        save_checkpoint(problems, checkpoint_dir, iteration)

        # Evaluate if evaluator provided
        if evaluator_fn is not None:
            metrics = evaluate_iteration(problems, evaluator_fn)
            metrics['iteration'] = iteration
            metrics['K'] = K
            metrics['M'] = M
            metrics['context_window'] = context_window

            print(f"\nIteration {iteration} Results:")
            print(f"  Mean Accuracy: {metrics['mean_acc']:.4f}")
            print(f"  Pass@{K}: {metrics['pass_at_k']:.4f}")

            # Save metrics
            with open(metrics_file, 'a') as f:
                f.write(json.dumps(metrics) + '\n')

    print(f"\n{'='*60}")
    print(f"Self-Evolve Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}\n")

    return problems


if __name__ == "__main__":
    # Example usage (can be customized)
    parser = argparse.ArgumentParser(description="Self-Evolve with Self-Aggregation")
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--dataset", type=str, default="lcb", choices=["lcb", "mbpp", "he"])
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--K", type=int, default=8, help="Number of rollouts per iteration")
    parser.add_argument("--M", type=int, default=4, help="Number of samples for aggregation")
    parser.add_argument("--T", type=int, default=5, help="Number of iterations")
    parser.add_argument("--context-window", type=int, default=1,
                       help="Context window: 1=Markovian, >1=multi-step, -1=full history")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    # Import dataset loader based on choice
    # This requires the dataset loaders from eval_code.py or similar
    print(f"Note: Dataset loaders need to be imported from your codebase")
    print(f"Example: from eval_code import lcb, mbpp, he")
