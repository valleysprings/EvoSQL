"""
Self-evolve for SQL generation task.

Usage:
    python src/self-evolve/run_sql_self_evolve.py \
        --model models/qwen3-30b \
        --dataset spider \
        --output results/self-evolve-sql/qwen3-30b \
        --K 8 --M 4 --T 5 \
        --context-window 1 \
        --temperature 1.0
"""

import sys
import os

# Add parent directories to path for imports
current_dir = os.path.dirname(__file__)
project_root = os.path.join(current_dir, '../..')
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'src'))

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

# Import SQL evaluation function
try:
    from rewards.sql import compute_score
    print("✓ Successfully imported compute_score from rewards.sql")
except ImportError as e:
    print(f"Warning: Could not import compute_score from rewards.sql: {e}")
    compute_score = None

# Import self_aggregation module
sys.path.insert(0, current_dir)
from self_aggregation import (
    self_evolve_loop,
    self_evolve_iteration,
    uniform_sample,
    manage_context_window,
)

# Import dataset preparation utilities
from utils.prepare_input_seq import get_input_seq


# ========== SQL Dataset Loaders ==========

def load_spider(
    split: str = 'dev',
    data_dir: str = 'data/Spider',
    database_path: str = None,
    limit: Optional[int] = None
):
    """
    Load Spider dataset.

    Args:
        split: 'dev' or 'train'
        data_dir: Spider data directory
        database_path: Path to databases
        limit: Limit number of samples (for testing)
    """
    if split == 'dev':
        data_file = os.path.join(data_dir, 'dev.json')
    elif split == 'train':
        data_file = os.path.join(data_dir, 'train_spider.json')
    else:
        raise ValueError(f"Unknown split: {split}")

    if database_path is None:
        if split == 'dev':
            database_path = os.path.join(data_dir, 'test_database')
        else:
            database_path = os.path.join(data_dir, 'database')

    table_value_cache_path = os.path.join(data_dir, f'spider{split}_db_id2sampled_db_values.json')
    table_info_cache_path = os.path.join(data_dir, f'spider{split}_db_id2db_info.json')

    print(f"Loading Spider {split} dataset from: {data_file}")

    with open(data_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    if limit:
        raw_data = raw_data[:limit]

    # Process each example to get input prompts
    data = []
    for example in tqdm(raw_data, desc=f"Processing Spider {split}"):
        # Get input sequence using existing utility
        input_seq = get_input_seq(
            data=example,
            database_path=database_path,
            dataset_name='spider',
            table_value_cache_path=table_value_cache_path,
            table_info_cache_path=table_info_cache_path
        )

        data.append({
            'prompt': input_seq,
            'ground_truth': {
                'db_id': example['db_id'],
                'sql': example['query'],
                'question': example['question']
            },
            'instruction': '',  # Already included in prompt
            'db_id': example['db_id'],
            'question': example['question'],
            'gold_sql': example['query']
        })

    print(f"Loaded {len(data)} problems from Spider {split}")
    return data


def load_bird(
    split: str = 'dev',
    data_dir: str = 'data/BIRD',
    database_path: str = None,
    limit: Optional[int] = None
):
    """
    Load BIRD dataset.

    Args:
        split: 'dev' or 'train'
        data_dir: BIRD data directory
        database_path: Path to databases
        limit: Limit number of samples (for testing)
    """
    if split == 'dev':
        data_file = os.path.join(data_dir, 'dev.json')
    elif split == 'train':
        data_file = os.path.join(data_dir, 'train.json')
    else:
        raise ValueError(f"Unknown split: {split}")

    if database_path is None:
        if split == 'dev':
            database_path = os.path.join(data_dir, 'dev_databases')
        else:
            database_path = os.path.join(data_dir, 'train_databases')

    table_value_cache_path = os.path.join(data_dir, f'bird{split}_db_id2sampled_db_values.json')
    table_info_cache_path = os.path.join(data_dir, f'bird{split}_db_id2db_info.json')

    print(f"Loading BIRD {split} dataset from: {data_file}")

    with open(data_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    if limit:
        raw_data = raw_data[:limit]

    # Process each example
    data = []
    for example in tqdm(raw_data, desc=f"Processing BIRD {split}"):
        input_seq = get_input_seq(
            data=example,
            database_path=database_path,
            dataset_name='bird',
            table_value_cache_path=table_value_cache_path,
            table_info_cache_path=table_info_cache_path
        )

        data.append({
            'prompt': input_seq,
            'ground_truth': {
                'db_id': example['db_id'],
                'sql': example['SQL'],
                'question': example['question'],
                'evidence': example.get('evidence', '')
            },
            'instruction': '',
            'db_id': example['db_id'],
            'question': example['question'],
            'gold_sql': example['SQL']
        })

    print(f"Loaded {len(data)} problems from BIRD {split}")
    return data


# ========== SQL-specific Evaluation ==========

def sql_evaluator_wrapper(candidates: List[str], ground_truth: Dict) -> Dict:
    """
    Wrapper for SQL evaluation compatible with self_evolve framework.

    Args:
        candidates: List of candidate SQL responses
        ground_truth: Ground truth dict with db_id and sql

    Returns:
        Dict with evaluation metrics
    """
    if compute_score is None:
        print("Warning: compute_score not available, returning dummy scores")
        return {
            "pred_accuracies": [0] * len(candidates),
            "mean_acc": 0.0,
            "pass_at_k": 0.0,
        }

    correct_bools = []
    for candidate in candidates:
        try:
            # compute_score expects specific format
            score = compute_score(
                data_source='spider',  # or 'bird'
                solution_str=candidate,
                ground_truth=ground_truth,
                extra_info=None
            )
            # Normalize score to 0 or 1
            # Total score ranges: format(±1) + exec(±2) + result(±3) + length(0-1.5) = -6 to 7.5
            # Consider it correct if score > 0
            is_correct = 1 if score > 0 else 0
            correct_bools.append(is_correct)
        except Exception as e:
            print(f"Error evaluating candidate: {e}")
            correct_bools.append(0)

    mean_acc = float(sum(correct_bools) / max(1, len(correct_bools)))
    pass_at_k = float(1.0 if any(correct_bools) else 0.0)

    return {
        "pred_accuracies": correct_bools,
        "mean_acc": mean_acc,
        "pass_at_k": pass_at_k,
    }


def evaluate_sql_iteration(
    problems: List[Dict],
    num_workers: int = 8,
) -> Dict[str, float]:
    """
    Evaluate all problems for current iteration (SQL-specific).

    Args:
        problems: List of problems with candidates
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
                executor.submit(sql_evaluator_wrapper, candidates, ground_truth)
            )

        for future in tqdm(futures, desc="Evaluating SQL"):
            result = future.result()
            mean_accs.append(result['mean_acc'])
            pass_at_ks.append(result['pass_at_k'])

    return {
        "mean_acc": sum(mean_accs) / max(1, len(mean_accs)),
        "pass_at_k": sum(pass_at_ks) / max(1, len(pass_at_ks)),
        "n_samples": len(mean_accs),
    }


# ========== Custom SQL Self-Evolve Loop ==========

def sql_self_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    K: int = 8,
    M: int = 4,
    T: int = 5,
    context_window: int = 1,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    resume: bool = False,
    **dataset_kwargs
):
    """
    SQL-specific self-evolve loop.

    Similar to self_evolve_loop but with SQL-specific configurations.
    """
    # Setup
    random.seed(seed)
    np.random.seed(seed)

    # Load model
    print(f"Loading model from: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)

    # Determine stop tokens based on model
    if "Qwen2.5-" in model_name or "OmniSQL-" in model_name:
        stop_token_ids = [151645]  # <|im_end|>
    elif "qwen3" in model_name.lower() or "Qwen3" in model_name:
        stop_token_ids = None  # Qwen3 uses top_p/top_k
    else:
        stop_token_ids = [151645]  # default

    print(f"Stop token IDs: {stop_token_ids}")

    # LLM configuration
    llm = LLM(
        model=model_name,
        dtype=dtype,
        tensor_parallel_size=tp_size,
        max_model_len=8192,
        gpu_memory_utilization=0.92,
        swap_space=42,
        enforce_eager=True,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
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
            'db_id': row.get('db_id', ''),
            'question': row.get('question', ''),
            'gold_sql': row.get('gold_sql', ''),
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
        from self_aggregation import load_latest_checkpoint
        loaded_problems, last_iter = load_latest_checkpoint(checkpoint_dir)
        if loaded_problems is not None:
            problems = loaded_problems
            start_iter = last_iter + 1
            print(f"Resuming from iteration {start_iter}")

    # Main loop
    print(f"\n{'='*60}")
    print(f"SQL Self-Evolve Configuration:")
    print(f"  Model: {model_name}")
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
            task_type="sql",  # SQL-specific
            seed=seed + iteration,
        )

        # Save checkpoint
        from self_aggregation import save_checkpoint
        save_checkpoint(problems, checkpoint_dir, iteration)

        # Evaluate
        metrics = evaluate_sql_iteration(problems, num_workers=8)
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
    print(f"SQL Self-Evolve Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}\n")

    return problems


def main():
    parser = argparse.ArgumentParser(description="Self-Evolve for SQL Generation")

    # Model and dataset
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--dataset", type=str, default="spider", choices=["spider", "bird"])
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "train"])
    parser.add_argument("--data-dir", type=str, default=None, help="Dataset directory")
    parser.add_argument("--database-path", type=str, default=None, help="Database path")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples (for testing)")

    # Output
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # Self-evolve hyperparameters
    parser.add_argument("--K", type=int, default=8, help="Number of rollouts per iteration")
    parser.add_argument("--M", type=int, default=4, help="Number of samples for aggregation")
    parser.add_argument("--T", type=int, default=5, help="Number of iterations")
    parser.add_argument("--context-window", type=int, default=1,
                       help="Context window: 1=Markovian, >1=multi-step, -1=full history")

    # Generation parameters
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)

    # Model parameters
    parser.add_argument("--tp-size", type=int, default=4, help="Tensor parallel size")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=1234)

    # Resume
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")

    args = parser.parse_args()

    # Set default data directories
    if args.data_dir is None:
        if args.dataset == 'spider':
            args.data_dir = 'data/Spider'
        elif args.dataset == 'bird':
            args.data_dir = 'data/BIRD'

    # Select dataset loader
    if args.dataset == 'spider':
        dataset_loader = load_spider
        dataset_kwargs = {
            'split': args.split,
            'data_dir': args.data_dir,
            'database_path': args.database_path,
            'limit': args.limit
        }
    elif args.dataset == 'bird':
        dataset_loader = load_bird
        dataset_kwargs = {
            'split': args.split,
            'data_dir': args.data_dir,
            'database_path': args.database_path,
            'limit': args.limit
        }

    # Run SQL self-evolve
    sql_self_evolve_loop(
        model_name=args.model,
        dataset_loader=dataset_loader,
        output_dir=args.output,
        K=args.K,
        M=args.M,
        T=args.T,
        context_window=args.context_window,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        tp_size=args.tp_size,
        dtype=args.dtype,
        seed=args.seed,
        resume=args.resume,
        **dataset_kwargs
    )


if __name__ == "__main__":
    main()
