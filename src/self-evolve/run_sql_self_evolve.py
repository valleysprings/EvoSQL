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
)
from variants import (
    RSASelfEvolve,
    ExecutionBasedSelfEvolve,
    SkeletonSelfEvolve,
    ConstrainedSelfEvolve,
)
from variants.rsa import self_evolve_loop
from variants.execution_based import self_evolve_loop_v2

# Import dataset preparation utilities
from utils.prepare_input_seq import get_input_seq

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

    if data_source.lower() == 'spider':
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
        db_path = os.path.join('data/NL2SQL/SynSQL-2.5M/databases', db_name, db_name + '.sqlite')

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


# ========== Export Functions ==========

def export_results_to_json(
    problems: List[Dict],
    output_file: str,
    data_source: str = 'spider',
) -> None:
    """
    Export final results to standard JSON format for evaluation.

    Args:
        problems: List of problems with candidates
        output_file: Output JSON file path
        data_source: Dataset name ('spider' or 'bird')
    """
    results = []

    for problem in problems:
        db_id = problem.get('db_id', '')
        question = problem.get('question', '')

        # Get all candidates from history
        candidate_history = problem.get('candidate_history', [])
        all_candidates = []
        for candidates in candidate_history:
            all_candidates.extend(candidates)

        # If no history, use current candidates
        if not all_candidates:
            all_candidates = problem.get('candidates', [])

        # Extract SQL from each candidate
        extracted_sqls = []
        for candidate in all_candidates:
            try:
                # Simple extraction using regex (same as extract_solution logic)
                sql_pattern = r'```(?:sql)?\s*(.*?)\s*```'
                sql_matches = list(re.finditer(sql_pattern, candidate, re.DOTALL))
                if sql_matches:
                    sql_code = sql_matches[-1].group(1).strip()
                    extracted_sqls.append(sql_code)
                else:
                    # If no SQL block found, try to extract from answer tags
                    answer_pattern = r'<answer>(.*?)</answer>'
                    answer_matches = list(re.finditer(answer_pattern, candidate, re.DOTALL))
                    if answer_matches:
                        answer_text = answer_matches[-1].group(1).strip()
                        sql_matches2 = list(re.finditer(sql_pattern, answer_text, re.DOTALL))
                        if sql_matches2:
                            sql_code = sql_matches2[-1].group(1).strip()
                            extracted_sqls.append(sql_code)
                        else:
                            extracted_sqls.append("")
                    else:
                        extracted_sqls.append("")
            except Exception as e:
                print(f"Warning: Failed to extract SQL from candidate: {e}")
                extracted_sqls.append("")

        # Use first valid SQL as the main query
        query = next((sql for sql in extracted_sqls if sql), "")

        # Build result entry
        result_entry = {
            "db_id": db_id,
            "query": query,
            "question": question,
            "pred_sqls": extracted_sqls,  # Save EXTRACTED SQLs (not raw responses) for Pass@k evaluation
        }

        # Add gold SQL for debugging (not used in evaluation)
        if 'gold_sql' in problem:
            result_entry['gold_sql'] = problem['gold_sql']

        results.append(result_entry)

    # Save to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(results)} results to: {output_file}")


def run_final_evaluation(
    pred_file: str,
    data_source: str = 'spider',
    split: str = 'dev',
    data_dir: str = None,
    sampling_num: int = 16,
) -> str:
    """
    Run final evaluation using standard evaluation scripts.

    Args:
        pred_file: Path to prediction JSON file
        data_source: Dataset name ('spider' or 'bird')
        split: Dataset split ('dev' or 'test')
        data_dir: Dataset directory
        sampling_num: Number of samples for Pass@k evaluation

    Returns:
        Summary text of evaluation results
    """
    import subprocess

    # Set default data directories
    if data_dir is None:
        if data_source == 'spider':
            data_dir = 'data/Spider'
        elif data_source == 'bird':
            data_dir = 'data/BIRD'

    # Prepare evaluation command based on dataset
    if data_source == 'spider':
        if split == 'dev':
            db_path = os.path.join(data_dir, 'database')
            gold_sql = os.path.join(data_dir, 'dev_gold.sql')
            table = os.path.join(data_dir, 'tables.json')
        else:
            db_path = os.path.join(data_dir, 'test_database')
            gold_sql = os.path.join(data_dir, 'test_gold.sql')
            table = os.path.join(data_dir, 'test_tables.json')

        cmd = [
            'python', 'src/evaluation_spider_post.py',
            '--pred', pred_file,
            '--gold', gold_sql,
            '--db_path', db_path + '/',
            '--table', table,
            '--mode', 'all_metrics',
            '--save_pred_sqls', 'False',
            '--sampling_num', str(sampling_num),
            '--save_dir', 'sh/eval/spider',
        ]

    elif data_source == 'bird':
        if split == 'dev':
            gold_json = os.path.join(data_dir, 'dev.json')
        else:
            gold_json = os.path.join(data_dir, 'train.json')
        db_path = os.path.join(data_dir, 'database')

        cmd = [
            'python', 'src/evaluation_bird_post.py',
            '--pred', pred_file,
            '--gold', gold_json,
            '--db_path', db_path,
            '--save_dir', 'sh/eval/bird',
            '--mode', 'all_metrics',
            '--sampling_num', str(sampling_num),
        ]

    else:
        raise ValueError(f"Unknown data source: {data_source}")

    print(f"\n{'='*60}")
    print(f"Running final evaluation...")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    # Run evaluation
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

        # Print output
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)

        # Try to find summary file
        summary_file = pred_file.replace('.json', '_all_metrics_summary.txt')
        if os.path.exists(summary_file):
            with open(summary_file, 'r') as f:
                summary = f.read()
            print(f"\n{'='*60}")
            print(f"Evaluation Summary:")
            print(f"{'='*60}")
            print(summary)
            return summary
        else:
            return "Evaluation completed but summary file not found."

    except subprocess.TimeoutExpired:
        return "Evaluation timed out after 1 hour."
    except Exception as e:
        return f"Evaluation failed: {e}"


# ========== Custom SQL Self-Evolve Loop ==========

def sql_self_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    data_source: str = 'spider',  # Dataset name for evaluation
    K: int = 8,
    M: int = 4,
    T: int = 5,
    final_K: int = None,  # Final iteration K (defaults to K if not specified)
    context_window: int = 1,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    resume: bool = False,
    enable_iter_eval: bool = False,  # Enable evaluation during iterations
    enable_final_eval: bool = True,  # Enable final evaluation with standard scripts
    **dataset_kwargs
):
    """
    SQL-specific self-evolve loop.

    Uses ExecutionBasedSelfEvolve (V2) with SQL-specific configurations.
    """
    # Use the refactored ExecutionBasedSelfEvolve class
    evolve = ExecutionBasedSelfEvolve(
        model_name=model_name,
        context_window=context_window,
        selection_strategy='best_first',
        exec_timeout=30.0,
        tp_size=tp_size,
        dtype=dtype,
        seed=seed,
    )

    # Run the evolve loop
    problems = evolve.evolve_loop(
        dataset_loader=dataset_loader,
        output_dir=output_dir,
        data_source=data_source,
        K=K,
        M=M,
        T=T,
        temperature=temperature,
        max_tokens=max_tokens,
        resume=resume,
        seed=seed,
        **dataset_kwargs
    )

    # Export final results to standard JSON format
    output_json = os.path.join(output_dir, f'{data_source}_self_evolve_results.json')
    export_results_to_json(problems, output_json, data_source=data_source)

    # Run final evaluation using standard evaluation scripts (if enabled)
    if enable_final_eval:
        print(f"\n{'='*60}")
        print(f"Running final evaluation with all metrics...")
        print(f"{'='*60}\n")

        # Determine split based on dataset_kwargs
        split = dataset_kwargs.get('split', 'dev')
        final_k = final_K if final_K else K

        summary = run_final_evaluation(
            pred_file=output_json,
            data_source=data_source,
            split=split,
            data_dir=dataset_kwargs.get('data_dir', None),
            sampling_num=final_k,
        )

        # Save summary
        summary_file = os.path.join(output_dir, 'evaluation_summary.txt')
        with open(summary_file, 'w') as f:
            f.write(summary)

        print(f"\n{'='*60}")
        print(f"All results saved to: {output_dir}")
        print(f"  - Checkpoints: {checkpoint_dir}")
        print(f"  - Predictions: {output_json}")
        print(f"  - Summary: {summary_file}")
        print(f"{'='*60}\n")
    else:
        final_k = final_K if final_K else K
        print(f"\n{'='*60}")
        print(f"Results saved to: {output_dir}")
        print(f"  - Checkpoints: {checkpoint_dir}")
        print(f"  - Predictions: {output_json}")
        print(f"\nRun evaluation manually with:")
        print(f"  python src/evaluation_{data_source}_post.py \\")
        print(f"    --pred {output_json} \\")
        print(f"    --mode all_metrics \\")
        print(f"    --sampling_num {final_k}")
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

    # Method selection
    parser.add_argument("--method", type=str, default="v3", choices=["rsa", "skeleton", "v2", "v3"],
                       help="Evolution method: rsa=Random Sample Aggregation (original), "
                            "skeleton=Skeleton-based Mutation, v2=Execution-based, "
                            "v3=Skeleton-constrained with verifier (recommended)")

    # Self-evolve hyperparameters
    parser.add_argument("--K", type=int, default=8, help="Number of rollouts per iteration (except final)")
    parser.add_argument("--final-K", type=int, default=None, help="Number of rollouts for final iteration (defaults to K if not set, recommend 16 to align with inference)")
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

    # Evaluation options
    parser.add_argument("--enable-iter-eval", action="store_true",
                       help="Enable evaluation during iterations (slow, disabled by default)")
    parser.add_argument("--disable-final-eval", action="store_true",
                       help="Disable final evaluation with standard scripts (enabled by default)")

    # Skeleton method specific options
    parser.add_argument("--use-llm-skeleton", action="store_true",
                       help="[Skeleton method] Use LLM for skeleton extraction (slower but better)")
    parser.add_argument("--use-llm-confidence", action="store_true", default=True,
                       help="[Skeleton method] Use LLM for confidence scoring (default: True)")
    parser.add_argument("--no-llm-confidence", action="store_false", dest="use_llm_confidence",
                       help="[Skeleton method] Disable LLM confidence scoring")

    # V3 method specific options
    parser.add_argument("--consistency-threshold", type=float, default=0.6,
                       help="[V3 method] Consistency threshold for skipping mutation (0-1)")
    parser.add_argument("--no-verifier", action="store_true",
                       help="[V3 method] Disable LLM verifier for confidence scoring")
    parser.add_argument("--no-skip-consistent", action="store_true",
                       help="[V3 method] Don't skip mutation for consistent problems")
    parser.add_argument("--first-round-temperature", type=float, default=None,
                       help="[V3 method] Temperature for first round (default: same as --temperature)")
    parser.add_argument("--min-mutation-rounds", type=int, default=0,
                       help="[V3 method] Force mutation for first N rounds regardless of consistency (default: 0)")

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

    # Run SQL self-evolve based on method selection
    if args.method == "rsa":
        # Original RSA method (Random Sample Aggregation)
        print(f"\n{'='*60}")
        print(f"Using RSA (Random Sample Aggregation) method")
        print(f"{'='*60}\n")

        from variants.rsa import self_evolve_loop as rsa_loop

        rsa_loop(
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
            task_type="sql",
            resume=args.resume,
            **dataset_kwargs
        )

    elif args.method == "skeleton":
        # Skeleton-based mutation method
        print(f"\n{'='*60}")
        print(f"Using Skeleton-based Mutation method")
        print(f"{'='*60}\n")

        from variants.skeleton import skeleton_evolve_loop

        skeleton_evolve_loop(
            model_name=args.model,
            dataset_loader=dataset_loader,
            output_dir=args.output,
            K=args.K,
            M=args.M,
            T=args.T,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
            resume=args.resume,
            use_llm_skeleton=args.use_llm_skeleton,
            use_llm_confidence=args.use_llm_confidence,
            **dataset_kwargs
        )

    elif args.method == "v3":
        # V3: Skeleton-constrained with verifier (recommended)
        print(f"\n{'='*60}")
        print(f"Using V3 (Skeleton-Constrained with Verifier) method")
        print(f"{'='*60}\n")

        from variants.constrained import skeleton_constrained_evolve_loop

        skeleton_constrained_evolve_loop(
            model_name=args.model,
            dataset_loader=dataset_loader,
            output_dir=args.output,
            data_source=args.dataset,
            K=args.K,
            M=args.M,
            T=args.T,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
            resume=args.resume,
            use_verifier=not args.no_verifier,
            consistency_threshold=args.consistency_threshold,
            skip_mutation_if_consistent=not args.no_skip_consistent,
            first_round_temperature=args.first_round_temperature,
            min_mutation_rounds=args.min_mutation_rounds,
            **dataset_kwargs
        )

    else:  # v2 (execution-based method)
        print(f"\n{'='*60}")
        print(f"Using V2 (Execution-based Selection) method")
        print(f"{'='*60}\n")

        sql_self_evolve_loop(
            model_name=args.model,
            dataset_loader=dataset_loader,
            output_dir=args.output,
            data_source=args.dataset,
            K=args.K,
            final_K=args.final_K,
            M=args.M,
            T=args.T,
            context_window=args.context_window,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
            resume=args.resume,
            enable_iter_eval=args.enable_iter_eval,
            enable_final_eval=not args.disable_final_eval,
            **dataset_kwargs
        )


if __name__ == "__main__":
    main()
