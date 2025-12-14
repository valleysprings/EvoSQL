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

# Import self-evolve modules (refactored)
sys.path.insert(0, current_dir)
from base import (
    uniform_sample,
    manage_context_window,
    save_checkpoint,
    load_latest_checkpoint,
    DEFAULT_CONSISTENCY_THRESHOLD,
    DEFAULT_VERIFIER_TEMPERATURE,
    DEFAULT_VERIFIER_MAX_TOKENS,
)
from variants.v1_rsa import RSASelfEvolve
from variants.v2_execution import ExecutionBasedSelfEvolve
from variants.v3_skeleton import SkeletonSelfEvolve

# Import dataset preparation utilities
from utils.preprocess.input_seq import get_input_seq

# Import centralized config
from config import create_llm, get_vllm_config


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
        split: 'dev' or 'test'
        data_dir: Spider data directory
        database_path: Path to databases
        limit: Limit number of samples (for testing)
    """
    if split == 'dev':
        data_file = os.path.join(data_dir, 'dev.json')
    elif split == 'test':
        data_file = os.path.join(data_dir, 'test.json')
    else:
        raise ValueError(f"Unknown split: {split}")

    if database_path is None:
        database_path = os.path.join(data_dir, 'test_database')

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
            dataset_name=f'spider-{split}',
            table_value_cache_path=table_value_cache_path,
            table_info_cache_path=table_info_cache_path
        )

        # Determine db_path for SQL execution
        db_id = example['db_id']
        db_path = os.path.join(database_path, db_id, f'{db_id}.sqlite')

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
            'gold_sql': example['query'],
            'db_path': db_path,  # Add db_path for SQL execution in V3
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
        database_path = os.path.join(data_dir, 'database')

    table_value_cache_path = os.path.join(data_dir, 'bird_db_id2sampled_db_values.json')
    table_info_cache_path = os.path.join(data_dir, 'bird_db_id2db_info.json')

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

        # Determine db_path for SQL execution
        db_id = example['db_id']
        db_path = os.path.join(database_path, db_id, f'{db_id}.sqlite')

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
            'gold_sql': example['SQL'],
            'db_path': db_path,  # Add db_path for SQL execution in V3
        })

    print(f"Loaded {len(data)} problems from BIRD {split}")
    return data


def load_synsql(
    split: str = 'full',
    data_dir: str = 'data',
    database_path: str = None,
    limit: Optional[int] = None
):
    """
    Load SynSQL-2.5M dataset from parquet files.

    Args:
        split: 'train', 'test', or 'full' (combined train+test)
        data_dir: Directory containing parquet files
        database_path: Path to databases
        limit: Limit number of samples
    """
    import pandas as pd

    if split == 'train':
        data_file = os.path.join(data_dir, 'train.parquet')
    elif split == 'test':
        data_file = os.path.join(data_dir, 'test.parquet')
    elif split == 'full':
        data_file = os.path.join(data_dir, 'full.parquet')
    else:
        raise ValueError(f"Unknown split: {split}")

    if database_path is None:
        database_path = os.path.join(data_dir, 'databases')

    print(f"Loading SynSQL {split} dataset from: {data_file}")

    df = pd.read_parquet(data_file)

    if limit:
        df = df.head(limit)

    data = []
    for idx, row in tqdm(df.iterrows(), desc=f"Processing SynSQL {split}", total=len(df)):
        db_id = row['db_id']
        db_path = os.path.join(database_path, db_id, f'{db_id}.sqlite')

        # Extract prompt from the prompt field (it's a list of dicts)
        prompt_data = row['prompt']
        if isinstance(prompt_data, list) and len(prompt_data) > 0:
            # Get the user message content which contains the full prompt
            prompt_text = prompt_data[0].get('content', '') if isinstance(prompt_data[0], dict) else str(prompt_data[0])
        else:
            prompt_text = str(prompt_data)

        # Get gold SQL from reward_model field
        reward_model = row.get('reward_model', {})
        if isinstance(reward_model, dict):
            ground_truth = reward_model.get('ground_truth', {})
            gold_sql = ground_truth.get('sql', row.get('sql', ''))
        else:
            gold_sql = row.get('sql', '')

        data.append({
            'prompt': prompt_text,
            'ground_truth': {
                'db_id': db_id,
                'sql': gold_sql,
                'question': row['question'],
            },
            'instruction': '',
            'db_id': db_id,
            'question': row['question'],
            'gold_sql': gold_sql,
            'db_path': db_path,
        })

    print(f"Loaded {len(data)} problems from SynSQL {split}")
    return data


# ========== SQL-specific Evaluation ==========

def sql_evaluator_wrapper(candidates: List[str], ground_truth: Dict, data_source: str = 'spider') -> Dict:
    """
    Wrapper for SQL evaluation compatible with self_evolve framework.

    Args:
        candidates: List of candidate SQL responses
        ground_truth: Ground truth dict with db_id and sql
        data_source: Dataset name ('spider' or 'bird')

    Returns:
        Dict with evaluation metrics
    """
    # Import exec_eval here to avoid circular imports
    try:
        import sys
        import os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../rewards'))
        from exec_eval import eval_exec_match
        from sql import extract_solution, parse_sql_from_answer
    except ImportError as e:
        print(f"Warning: Could not import evaluation functions: {e}")
        return {
            "pred_accuracies": [0] * len(candidates),
            "mean_acc": 0.0,
            "pass_at_k": 0.0,
        }

    # Determine database path based on data source
    db_name = ground_truth.get('db_id', '').replace('\n', '').strip()
    gold_sql = re.sub(r'\s+', ' ', ground_truth.get('sql', ''))

    if data_source.lower() in ['spider-dev', 'spider-test']:
        # For Spider dataset, check both test_database (dev) and database (train)
        test_db_path = os.path.join('data/Spider/test_database', db_name, db_name + '.sqlite')
        train_db_path = os.path.join('data/Spider/database', db_name, db_name + '.sqlite')
        if os.path.exists(test_db_path):
            db_path = test_db_path
        elif os.path.exists(train_db_path):
            db_path = train_db_path
        else:
            db_path = test_db_path  # fallback
    elif data_source.lower() == 'bird':
        # For BIRD dataset
        db_path = os.path.join('data/BIRD/database', db_name, db_name + '.sqlite')
    else:
        # Default path
        db_path = os.path.join('data/SynSQL-2.5M/databases', db_name, db_name + '.sqlite')

    correct_bools = []
    for candidate in candidates:
        try:
            # Extract SQL from candidate response
            answer_text, think_text, processed_str = extract_solution(candidate)
            if answer_text is None:
                # Failed to extract answer
                correct_bools.append(0)
                continue

            # Parse SQL from answer
            pred_sql = parse_sql_from_answer(answer_text)
            if pred_sql is None or len(pred_sql.strip()) == 0:
                # No valid SQL found
                correct_bools.append(0)
                continue

            # Normalize whitespace
            pred_sql = re.sub(r'\s+', ' ', pred_sql)

            # Evaluate using exec_eval
            exec_status = eval_exec_match(
                db_path, pred_sql, gold_sql,
                plug_value=False,
                keep_distinct=False,
                progress_bar_for_each_datapoint=False
            )

            # Only consider 'Match' as correct
            is_correct = 1 if exec_status == 'Match' else 0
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
    data_source: str = 'spider',
    num_workers: int = 8,
    enable_eval: bool = False,
) -> Dict[str, float]:
    """
    Evaluate all problems for current iteration (SQL-specific).

    Args:
        problems: List of problems with candidates
        data_source: Dataset name ('spider' or 'bird')
        num_workers: Number of parallel workers
        enable_eval: Whether to enable detailed evaluation (can be slow and error-prone)

    Returns:
        Aggregated metrics
    """
    if not enable_eval:
        # Skip detailed evaluation during iteration
        return {
            "mean_acc": -1.0,  # Placeholder
            "pass_at_k": -1.0,  # Placeholder
            "n_samples": len(problems),
        }

    mean_accs = []
    pass_at_ks = []

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        for problem in problems:
            candidates = problem.get('candidates', [])
            ground_truth = problem['ground_truth']
            futures.append(
                executor.submit(sql_evaluator_wrapper, candidates, ground_truth, data_source)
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


def main():
    parser = argparse.ArgumentParser(description="Self-Evolve for SQL Generation")

    # Model and dataset
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--critic-model", type=str, default=None,
                       help="Separate critic model for scoring (if different from --model)")
    parser.add_argument("--dataset", type=str, default="spider-dev",
                       choices=["spider-dev", "spider-test", "bird", "synsql"])
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "test", "train", "full"])
    parser.add_argument("--data-dir", type=str, default=None, help="Dataset directory")
    parser.add_argument("--database-path", type=str, default=None, help="Database path")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples (for testing)")

    # Data sharding for parallel execution
    parser.add_argument("--shard-id", type=int, default=None,
                       help="Shard ID for data parallel (0-indexed). Use with --num-shards")
    parser.add_argument("--num-shards", type=int, default=None,
                       help="Total number of shards. Each shard processes 1/num_shards of data")

    # Output
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # Method selection
    parser.add_argument("--method", type=str, default="v3", choices=["v1", "v2", "v3"],
                       help="Evolution method: v1=Random Sample Aggregation (baseline), "
                            "v2=Execution-based Selection, "
                            "v3=Skeleton-based with LLM verifier (recommended)")

    # Self-evolve hyperparameters
    parser.add_argument("--K", type=int, default=8, help="Number of rollouts per iteration (except final)")
    parser.add_argument("--final-K", type=int, default=None, help="Number of rollouts for final iteration (defaults to K if not set, recommend 16 to align with inference)")
    parser.add_argument("--M", type=int, default=4, help="Number of samples for aggregation (ignored if --M-list is provided)")
    parser.add_argument("--M-list", type=str, default=None, help="Comma-separated list of M values to run in sequence (e.g., '1,2,4'). Loads model once!")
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

    # Skeleton method specific options
    parser.add_argument("--use-llm-skeleton", action="store_true",
                       help="[Skeleton method] Use LLM for skeleton extraction (slower but better)")

    # Verifier options (shared by Skeleton and V3)
    parser.add_argument("--use-verifier", action="store_true", default=True,
                       help="[Skeleton/V3] Use LLM verifier for scoring (default: True)")
    parser.add_argument("--no-verifier", action="store_false", dest="use_verifier",
                       help="[Skeleton/V3] Disable LLM verifier")

    # V3 method specific options
    parser.add_argument("--consistency-threshold", type=float, default=DEFAULT_CONSISTENCY_THRESHOLD,
                       help="[V3 method] Consistency threshold for skipping mutation (0-1)")
    parser.add_argument("--no-skip-consistent", action="store_true",
                       help="[Skeleton] Don't skip mutation for consistent problems")
    parser.add_argument("--first-round-temperature", type=float, default=None,
                       help="Temperature for first round (default: same as --temperature)")

    # NEW: Result-oriented mutation strategy
    parser.add_argument("--only-mutate-valid", action="store_true", default=True,
                       help="[V3] Only select valid candidates (syntax_valid AND has_result) for mutation base")
    parser.add_argument("--no-only-mutate-valid", action="store_false", dest="only_mutate_valid",
                       help="[V3] Allow all candidates (including invalid) for mutation base")
    parser.add_argument("--force-mutation", action="store_true", default=False,
                       help="[V3] Force mutation even when LLM selects NONE (use GENERAL target)")
    parser.add_argument("--rollout-multiplier", type=int, default=1,
                       help="[V3] Over-generate N*K candidates when valid <= K//2 (default 1 = no over-sampling, recommend 3)")

    # Debug options
    parser.add_argument("--debug", action="store_true", default=False,
                       help="Enable on-the-fly debug detection of high-confidence wrong predictions (logs to logs/debug/)")

    args = parser.parse_args()

    # Set default data directories
    if args.data_dir is None:
        if args.dataset in ['spider-dev', 'spider-test']:
            args.data_dir = 'data/Spider'
        elif args.dataset == 'bird':
            args.data_dir = 'data/BIRD'
        elif args.dataset == 'synsql':
            args.data_dir = 'data/SynSQL-2.5M'

    # Select dataset loader
    if args.dataset in ['spider-dev', 'spider-test']:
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
    elif args.dataset == 'synsql':
        dataset_loader = load_synsql
        dataset_kwargs = {
            'split': args.split,
            'data_dir': args.data_dir,
            'database_path': args.database_path,
            'limit': args.limit
        }

    # Parse M values (single or list)
    if args.M_list:
        M_values = [int(m.strip()) for m in args.M_list.split(',')]
        print(f"\n{'='*60}")
        print(f"Multi-M mode: Running experiments for M = {M_values}")
        print(f"Model will be loaded ONCE for all M values!")
        print(f"{'='*60}\n")
    else:
        M_values = [args.M]

    # Helper function to apply sharding to dataset
    def apply_sharding(dataset, shard_id, num_shards):
        """Split dataset into shards and return the shard for this worker."""
        if shard_id is None or num_shards is None:
            return dataset
        total = len(dataset)
        shard_size = (total + num_shards - 1) // num_shards  # ceiling division
        start = shard_id * shard_size
        end = min(start + shard_size, total)
        print(f"Sharding: shard {shard_id}/{num_shards}, samples {start}-{end} of {total}")
        return dataset[start:end]

    # Run SQL self-evolve based on method selection
    if args.method == "v1":
        # V1: RSA (Random Sample Aggregation) - baseline
        print(f"\n{'='*60}")
        print(f"Using V1 (Random Sample Aggregation) method")
        print(f"{'='*60}\n")

        # Load model ONCE (shared across all M values)
        print("Loading model (will be shared across all M values)...")
        evolve = RSASelfEvolve(
            model_name=args.model,
            context_window=args.context_window,
            first_round_temperature=args.first_round_temperature,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
        )
        evolve.setup()  # Load model once

        # Load dataset ONCE
        print("Loading dataset...")
        dataset = dataset_loader(**dataset_kwargs)
        dataset = apply_sharding(dataset, args.shard_id, args.num_shards)

        for M in M_values:
            output_dir = args.output if len(M_values) == 1 else os.path.join(args.output, f'M{M}')
            print(f"\n{'#'*60}")
            print(f"# Running M={M} experiment")
            print(f"# Output: {output_dir}")
            print(f"{'#'*60}\n")

            # Initialize fresh problems for this M
            problems = evolve.initialize_problems(dataset)

            # Setup output directories
            os.makedirs(output_dir, exist_ok=True)
            checkpoint_dir = os.path.join(output_dir, 'checkpoints')
            os.makedirs(checkpoint_dir, exist_ok=True)

            # Resume logic
            start_iter = 0
            if args.resume:
                loaded_problems, last_iter = load_latest_checkpoint(checkpoint_dir)
                if loaded_problems is not None:
                    problems = loaded_problems
                    start_iter = last_iter + 1
                    print(f"Resuming from iteration {start_iter}")

            # Print config
            evolve.print_config(args.K, M, args.T, args.temperature, args.max_tokens)

            # Main loop
            for iteration in range(start_iter, args.T):
                problems = evolve.run_iteration(
                    problems=problems,
                    K=args.K,
                    M=M,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    iteration=iteration,
                    T=args.T,
                    seed=args.seed,
                )
                save_checkpoint(problems, checkpoint_dir, iteration)

            # Export results
            output_json = os.path.join(output_dir, f'{args.dataset}_self_evolve_results.json')
            evolve.export_results(problems, output_json, args.dataset)
            print(f"\n✓ M={M} completed, results saved to: {output_dir}")

    elif args.method == "v3":
        # V3: Skeleton-based with LLM verifier (recommended)
        print(f"\n{'='*60}")
        print(f"Using V3 (Skeleton-based with LLM Verifier) method")
        if args.critic_model and args.critic_model != args.model:
            print(f"Dual model mode: generator={args.model}, critic={args.critic_model}")
        print(f"{'='*60}\n")

        # Extract debug config from output path and args
        # Expected path format: eval_tmp/inference/{limit_prefix}/{version}/{model}/{method}/{dataset}/
        debug_config = {
            'dataset': args.dataset,
        }
        # Try to extract from output path
        output_parts = args.output.replace('\\', '/').split('/')
        # Look for limit prefix (limitXXX or full)
        for part in output_parts:
            if part.startswith('limit') or part == 'full':
                debug_config['limit_prefix'] = part
            elif part in ['v1', 'v2', 'v3', 'v3-overgen', 'v3-force', 'v3-force-overgen']:
                debug_config['version'] = part
            elif part in ['origin', 'dapo', 'drgrpo', 'grpo']:
                debug_config['method'] = part
            elif 'qwen' in part.lower():
                debug_config['model'] = part

        # Load model(s)
        print("Loading model(s)...")
        evolve = SkeletonSelfEvolve(
            model_name=args.model,
            critic_model_name=args.critic_model,
            critic_tp_size=1,  # Use single GPU for critic
            use_llm_skeleton=args.use_llm_skeleton,
            use_verifier=args.use_verifier,
            verifier_temperature=DEFAULT_VERIFIER_TEMPERATURE,
            verifier_max_tokens=DEFAULT_VERIFIER_MAX_TOKENS,
            first_round_temperature=args.first_round_temperature,
            consistency_threshold=args.consistency_threshold,
            skip_mutation_if_consistent=not args.no_skip_consistent,
            exec_timeout=30.0,
            only_mutate_valid=args.only_mutate_valid,
            force_mutation=args.force_mutation,
            rollout_multiplier=args.rollout_multiplier,
            debug=args.debug,
            debug_log_dir=args.output,  # Each shard writes to its own output dir
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
        )
        # Set debug config for structured logging
        evolve.debug_config = debug_config
        evolve.setup()  # Load model once

        # Load dataset ONCE
        print("Loading dataset...")
        dataset = dataset_loader(**dataset_kwargs)
        dataset = apply_sharding(dataset, args.shard_id, args.num_shards)

        # Run experiments for each M value
        for M in M_values:
            output_dir = args.output if len(M_values) == 1 else os.path.join(args.output, f'M{M}')
            print(f"\n{'#'*60}")
            print(f"# Running M={M} experiment")
            print(f"# Output: {output_dir}")
            print(f"{'#'*60}\n")

            # Initialize fresh problems for this M
            problems = evolve.initialize_problems(dataset)

            # Setup output directories
            os.makedirs(output_dir, exist_ok=True)
            checkpoint_dir = os.path.join(output_dir, 'checkpoints')
            os.makedirs(checkpoint_dir, exist_ok=True)

            # Resume logic
            start_iter = 0
            if args.resume:
                loaded_problems, last_iter = load_latest_checkpoint(checkpoint_dir)
                if loaded_problems is not None:
                    problems = loaded_problems
                    start_iter = last_iter + 1
                    print(f"Resuming from iteration {start_iter}")

            # Print config
            evolve.print_config(args.K, M, args.T, args.temperature, args.max_tokens)

            # Main loop
            for iteration in range(start_iter, args.T):
                problems = evolve.run_iteration(
                    problems=problems,
                    K=args.K,
                    M=M,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    iteration=iteration,
                    T=args.T,
                    seed=args.seed,
                )
                save_checkpoint(problems, checkpoint_dir, iteration)

            # Export results
            output_json = os.path.join(output_dir, f'{args.dataset}_self_evolve_results.json')
            evolve.export_results(problems, output_json, args.dataset)
            print(f"\n✓ M={M} completed, results saved to: {output_dir}")

    else:  # v2 (execution-based method)
        print(f"\n{'='*60}")
        print(f"Using V2 (Execution-based Selection) method")
        print(f"{'='*60}\n")

        # Load model ONCE (shared across all M values)
        print("Loading model (will be shared across all M values)...")
        evolve = ExecutionBasedSelfEvolve(
            model_name=args.model,
            context_window=args.context_window,
            selection_strategy='best_first',
            exec_timeout=30.0,
            first_round_temperature=args.first_round_temperature,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
        )
        evolve.setup()  # Load model once

        # Load dataset ONCE
        print("Loading dataset...")
        dataset = dataset_loader(**dataset_kwargs)
        dataset = apply_sharding(dataset, args.shard_id, args.num_shards)

        for M in M_values:
            output_dir = args.output if len(M_values) == 1 else os.path.join(args.output, f'M{M}')
            print(f"\n{'#'*60}")
            print(f"# Running M={M} experiment")
            print(f"# Output: {output_dir}")
            print(f"{'#'*60}\n")

            # Initialize fresh problems for this M
            problems = evolve.initialize_problems(dataset)

            # Setup output directories
            os.makedirs(output_dir, exist_ok=True)
            checkpoint_dir = os.path.join(output_dir, 'checkpoints')
            os.makedirs(checkpoint_dir, exist_ok=True)

            # Resume logic
            start_iter = 0
            if args.resume:
                loaded_problems, last_iter = load_latest_checkpoint(checkpoint_dir)
                if loaded_problems is not None:
                    problems = loaded_problems
                    start_iter = last_iter + 1
                    print(f"Resuming from iteration {start_iter}")

            # Print config
            evolve.print_config(args.K, M, args.T, args.temperature, args.max_tokens)

            # Main loop
            for iteration in range(start_iter, args.T):
                problems = evolve.run_iteration(
                    problems=problems,
                    K=args.K,
                    M=M,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    iteration=iteration,
                    T=args.T,
                    seed=args.seed,
                )
                save_checkpoint(problems, checkpoint_dir, iteration)

            # Export results
            output_json = os.path.join(output_dir, f'{args.dataset}_self_evolve_results.json')
            evolve.export_results(problems, output_json, args.dataset)
            print(f"\n✓ M={M} completed, results saved to: {output_dir}")


if __name__ == "__main__":
    main()
