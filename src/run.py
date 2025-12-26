"""
Self-evolve for SQL generation task.

Usage:
    python src/run.py \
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
project_root = os.path.join(current_dir, '..')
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
    from multi_turn.rewards.single_turn import compute_score
    print("✓ Successfully imported compute_score from multi_turn.rewards.single_turn")
except ImportError as e:
    print(f"Warning: Could not import compute_score from multi_turn.rewards.single_turn: {e}")
    compute_score = None

# Import self-evolve modules
from multi_turn.variants.iteration_evolve import IterationEvolve
from multi_turn.variants.lineage_evolve import LineageEvolve
from multi_turn.base.base_evolve import load_latest_checkpoint, save_checkpoint

# Import dataset loaders
from utils.preprocess.dataloader import load_spider, load_bird, load_synsql

# Import centralized config
from multi_turn.config import create_llm, get_vllm_config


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

    # Resume
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")

    # Output
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # Method selection
    parser.add_argument("--method", type=str, default="lineage",
                       choices=["iteration", "lineage"],
                       help="Evolution method: iteration=Markovian aggregation, "
                            "lineage=Critic-guided with LLM scoring (recommended)")

    # Self-evolve hyperparameters
    parser.add_argument("--K", type=int, default=8, help="Number of rollouts per iteration")
    parser.add_argument("--M", type=int, default=4, help="Number of samples for aggregation")
    parser.add_argument("--M-list", type=str, default=None,
                       help="Comma-separated list of M values to run in sequence (e.g., '1,2,4')")
    parser.add_argument("--T", type=int, default=5, help="Number of iterations")

    # Generation parameters
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)

    # Model parameters
    parser.add_argument("--tp-size", type=int, default=4, help="Tensor parallel size")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=1234)

    # Iteration-evolve specific
    parser.add_argument("--prompt-style", type=str, default="exec",
                       choices=["rsa", "exec"],
                       help="[Iteration] Prompt style: rsa=no exec info (v1), exec=with exec info (v2)")
    parser.add_argument("--markovian", action="store_true", default=False,
                       help="[Iteration] Use Markovian aggregation (only last round). Default: full history")

    # Lineage-evolve specific
    parser.add_argument("--use-verifier", action="store_true", default=True,
                       help="[Lineage] Use LLM verifier for scoring (default: True)")
    parser.add_argument("--no-verifier", action="store_false", dest="use_verifier",
                       help="[Lineage] Disable LLM verifier")
    parser.add_argument("--consistency-threshold", type=float, default=None,
                       help="[Lineage] Consistency threshold for skipping evolution")
    parser.add_argument("--no-skip-consistent", action="store_true",
                       help="[Lineage] Don't skip evolution for consistent problems")
    parser.add_argument("--first-round-temperature", type=float, default=None,
                       help="Temperature for first round (default: same as --temperature)")
    parser.add_argument("--force-evolve", action="store_true", default=False,
                       help="[Lineage] Force evolution even when LLM selects NONE")
    parser.add_argument("--rollout-multiplier", type=int, default=1,
                       help="[Lineage] Over-generate N*K candidates when valid <= K//2")
    parser.add_argument("--gamma", type=float, default=0.9,
                       help="[Lineage] Decay factor for temporal score discount (0 < gamma <= 1, default 0.9)")

    # Debug options
    parser.add_argument("--debug", action="store_true", default=False,
                       help="Enable on-the-fly debug detection")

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

    # Parse M values
    if args.M_list:
        M_values = [int(m.strip()) for m in args.M_list.split(',')]
        print(f"\nMulti-M mode: Running experiments for M = {M_values}")
    else:
        M_values = [args.M]

    # Helper function to apply sharding
    def apply_sharding(dataset, shard_id, num_shards):
        if shard_id is None or num_shards is None:
            return dataset
        total = len(dataset)
        shard_size = (total + num_shards - 1) // num_shards
        start = shard_id * shard_size
        end = min(start + shard_size, total)
        print(f"Sharding: shard {shard_id}/{num_shards}, samples {start}-{end} of {total}")
        return dataset[start:end]

    # Run based on method
    if args.method == "iteration":
        # Infer selection strategy from prompt style
        selection_strategy = "random" if args.prompt_style == "rsa" else "exec_first"
        agg_mode = "Markovian (last round)" if args.markovian else "Full history"

        print(f"\n{'='*60}")
        print(f"Using Iteration-Evolve")
        print(f"Prompt style: {args.prompt_style} (selection: {selection_strategy})")
        print(f"Aggregation: {agg_mode}")
        print(f"{'='*60}\n")

        evolve = IterationEvolve(
            model_name=args.model,
            selection_strategy=selection_strategy,
            markovian=args.markovian,
            first_round_temperature=args.first_round_temperature,
            prompt_style=args.prompt_style,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
        )
        evolve.setup()

        print("Loading dataset...")
        dataset = dataset_loader(**dataset_kwargs)
        dataset = apply_sharding(dataset, args.shard_id, args.num_shards)

        for M in M_values:
            output_dir = args.output if len(M_values) == 1 else os.path.join(args.output, f'M{M}')
            print(f"\n{'#'*60}")
            print(f"# Running M={M} experiment")
            print(f"# Output: {output_dir}")
            print(f"{'#'*60}\n")

            problems = evolve.initialize_problems(dataset)
            os.makedirs(output_dir, exist_ok=True)
            checkpoint_dir = os.path.join(output_dir, 'checkpoints')
            os.makedirs(checkpoint_dir, exist_ok=True)

            start_iter = 0
            if args.resume:
                loaded, last_iter = load_latest_checkpoint(checkpoint_dir)
                if loaded is not None:
                    problems = loaded
                    start_iter = last_iter + 1
                    print(f"Resuming from iteration {start_iter}")

            evolve.print_config(args.K, M, args.T, args.temperature, args.max_tokens)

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

            output_json = os.path.join(output_dir, f'{args.dataset}_self_evolve_results.json')
            evolve.export_results(problems, output_json, args.dataset)
            print(f"\n✓ M={M} completed, results saved to: {output_dir}")

    else:  # lineage
        print(f"\n{'='*60}")
        print(f"Using Lineage-Evolve (Critic-guided)")
        if args.critic_model and args.critic_model != args.model:
            print(f"Dual model mode: generator={args.model}, critic={args.critic_model}")
        print(f"{'='*60}\n")

        evolve = LineageEvolve(
            model_name=args.model,
            critic_model_name=args.critic_model,
            critic_tp_size=1,
            use_verifier=args.use_verifier,
            first_round_temperature=args.first_round_temperature,
            consistency_threshold=args.consistency_threshold,
            skip_evolve_if_consistent=not args.no_skip_consistent,
            force_evolve=args.force_evolve,
            rollout_multiplier=args.rollout_multiplier,
            gamma=args.gamma,
            debug=args.debug,
            debug_log_dir=args.output,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
        )
        evolve.setup()

        print("Loading dataset...")
        dataset = dataset_loader(**dataset_kwargs)
        dataset = apply_sharding(dataset, args.shard_id, args.num_shards)

        for M in M_values:
            output_dir = args.output if len(M_values) == 1 else os.path.join(args.output, f'M{M}')
            print(f"\n{'#'*60}")
            print(f"# Running M={M} experiment")
            print(f"# Output: {output_dir}")
            print(f"{'#'*60}\n")

            problems = evolve.initialize_problems(dataset)
            os.makedirs(output_dir, exist_ok=True)
            checkpoint_dir = os.path.join(output_dir, 'checkpoints')
            os.makedirs(checkpoint_dir, exist_ok=True)

            start_iter = 0
            if args.resume:
                loaded, last_iter = load_latest_checkpoint(checkpoint_dir)
                if loaded is not None:
                    problems = loaded
                    start_iter = last_iter + 1
                    print(f"Resuming from iteration {start_iter}")

            evolve.print_config(args.K, M, args.T, args.temperature, args.max_tokens)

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

            output_json = os.path.join(output_dir, f'{args.dataset}_self_evolve_results.json')
            evolve.export_results(problems, output_json, args.dataset)
            print(f"\n✓ M={M} completed, results saved to: {output_dir}")


if __name__ == "__main__":
    main()
