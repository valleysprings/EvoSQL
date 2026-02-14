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

# Start import timing immediately
import time as _time
_import_start = _time.time()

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
import json
import re
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle

# Import self-evolve modules
from variants.iteration_evolve import IterationEvolve
from variants.lineage_evolve import LineageEvolve
from memory.pool import Pool

# Import dataset loaders
from utils.preprocess.dataloader import load_spider, load_bird, load_synsql

# Import argument parser
from utils.parser.args import parse_args

# Import centralized config
from config import create_llm, get_vllm_config

# Import loggers
from utils.logger import TimeLogger, ProgressLogger, set_global_time_logger
from utils.logger.result_logger import export_results

# Import grid search evaluation
from utils.eval.grid_eval import run_grid_search_evaluation

# Record import time
_import_duration = _time.time() - _import_start


def run_grid_eval(
    args,
    evolve,
    dataset,
    M_values: list,
    time_logger: TimeLogger,
    logger: ProgressLogger,
):
    """
    Common multi-turn evolution loop for both iteration and lineage methods.
    """
    for M in M_values:
        output_dir = args.output if len(M_values) == 1 else os.path.join(args.output, f'M{M}')
        logger.subsection(f"M={M} Experiment")
        logger.info(f"Output: {output_dir}")

        # Fresh debug logs per M
        m_suffix = f'_M{M}' if len(M_values) > 1 else ''
        if hasattr(evolve, 'critic_logger'):
            evolve.critic_logger.reset(m_suffix)
        if hasattr(evolve, 'llm_logger'):
            evolve.llm_logger.reset(m_suffix)

        # Fresh state for each M (initialize_problems resets evolution keys)
        problems = Pool.initialize_problems(dataset)
        os.makedirs(output_dir, exist_ok=True)
        checkpoint_dir = os.path.join(output_dir, 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)

        start_iter = 0
        if args.resume:
            loaded, last_iter = Pool.load_latest(checkpoint_dir)
            if loaded is not None:
                problems = loaded
                start_iter = last_iter + 1
                logger.info(f"Resuming from iteration {start_iter}")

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
            Pool.save_all(problems, checkpoint_dir, iteration)

            # Check for early termination (set when active_ratio < min_active_ratio)
            if problems and problems[0]._evolve_terminated:
                logger.info(f"Evolution terminated early at iteration {iteration}")
                break

        output_json = os.path.join(output_dir, f'{args.dataset}_self_evolve_results.json')
        export_results(
            problems=problems,
            output_file=output_json,
            data_source=args.dataset,
            method_tag=evolve.method_tag,
            limit_prefix=evolve.limit_prefix,
            dataset=evolve.dataset,
            variant=evolve.variant,
            model_tag=evolve.model_tag,
            debug=args.debug,
            m_suffix=m_suffix,
        )
        logger.info(f"M={M} completed, results saved to: {output_dir}")

    # Print and save timing summary
    time_logger.print_summary()
    time_logger.save_summary()

    # Run evaluation
    if args.eval:
        # Single turn (T=1, M=1): direct evaluation without grid search
        if args.T == 1 and M_values == [1]:
            logger.subsection("Single-Turn Evaluation")
            pred_file = os.path.join(args.output, f'{args.dataset}_self_evolve_results.json')

            with time_logger.time('evaluation'):
                if args.dataset == 'bird':
                    from utils.eval.evaluation_bird import run_eval
                    run_eval(
                        gold_file=os.path.join(args.data_dir, 'dev.json'),
                        pred_file=pred_file,
                        db_path=args.database_path or os.path.join(args.data_dir, 'database'),
                        mode='all_metrics',
                        save_dir=args.output,
                        sampling_num=args.K,
                        limit=args.limit,
                    )
                elif args.dataset in ['spider-dev', 'spider-test']:
                    from utils.eval.evaluation_spider import run_spider_eval
                    gold_file = os.path.join(args.data_dir, 'dev_gold.sql' if args.dataset == 'spider-dev' else 'test_gold.sql')
                    table_file = os.path.join(args.data_dir, 'tables.json')
                    run_spider_eval(
                        gold_file=gold_file,
                        pred_file=pred_file,
                        db_path=args.database_path or os.path.join(args.data_dir, 'test_database'),
                        table=table_file,
                        mode='all_metrics',
                        save_dir=args.output,
                        sampling_num=args.K,
                        limit=args.limit,
                    )
        else:
            # Multi-turn: grid search evaluation over (T, M, K)
            eval_K_values = [int(k.strip()) for k in args.eval_K_values.split(',')]
            run_grid_search_evaluation(
                base_dir=args.output,
                dataset=args.dataset,
                data_dir=args.data_dir,
                database_path=args.database_path,
                M_values=M_values,
                T=args.T,
                K_values=eval_K_values,
                logger=logger,
                limit=args.limit,
            )

    logger.section("COMPLETED")


def main():
    args = parse_args()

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
    else:
        M_values = [args.M]

    # Build path components for logging
    limit_prefix = f"limit{args.limit}" if args.limit else "full"
    model_tag = os.path.basename(args.model.rstrip('/'))
    variant = "origin"  # TODO: add --variant arg if needed

    # Helper function to apply sharding
    def apply_sharding(dataset, shard_id, num_shards, logger):
        if shard_id is None or num_shards is None:
            return dataset
        total = len(dataset)
        shard_size = (total + num_shards - 1) // num_shards
        start = shard_id * shard_size
        end = min(start + shard_size, total)
        logger.info(f"Sharding: shard {shard_id}/{num_shards}, samples {start}-{end} of {total}")
        return dataset[start:end]

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Create loggers
    time_logger = TimeLogger(log_dir=args.output, enabled=True)
    set_global_time_logger(time_logger)

    logger = ProgressLogger(
        verbose=True,
        debug=args.debug,
        log_dir=args.output if args.debug else None,
    )

    # Log import time
    time_logger.log_instant('import', _import_duration)

    # Run based on method
    if args.method == "single":
        # Single turn is just T=1 iteration with no evolution
        time_logger.set_method('single')
        logger.section("Single-Turn Text2SQL (T=1)")
        logger.info(f"K: {args.K} candidates")

        # Use IterationEvolve with T=1
        evolve = IterationEvolve(
            model_name=args.model,
            selection_strategy="exec_first",
            markovian=True,
            prompt_style="exec",
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
            debug=args.debug,
            logger=logger,
            verbose=args.verbose,
            eval_base="eval_tmp",
            limit_prefix=limit_prefix,
            method_tag="single_turn",
            dataset=args.dataset,
            variant=variant,
            model_tag=model_tag,
            time_logger=time_logger,
            num_workers=args.num_workers,
            sql_timeout=args.sql_timeout,
        )

        with time_logger.time('model_load'):
            evolve.setup()

        logger.info("Loading dataset...")
        with time_logger.time('dataset_load'):
            dataset = dataset_loader(**dataset_kwargs)
            dataset = apply_sharding(dataset, args.shard_id, args.num_shards, logger)

        # Override T=1, M=[1] for single turn
        args.T = 1
        run_grid_eval(args, evolve, dataset, [1], time_logger, logger)

    elif args.method == "iteration":
        time_logger.set_method('iteration')

        # Infer selection strategy from prompt style
        selection_strategy = "random" if args.prompt_style == "rsa" else "exec_first"
        agg_mode = "Markovian (last round)" if args.markovian else "Full history"

        logger.section("Iteration-Evolve")
        logger.info(f"Prompt style: {args.prompt_style} (selection: {selection_strategy})")
        logger.info(f"Aggregation: {agg_mode}")
        if len(M_values) > 1:
            logger.info(f"Multi-M mode: M = {M_values}")

        evolve = IterationEvolve(
            model_name=args.model,
            selection_strategy=selection_strategy,
            markovian=args.markovian,
            prompt_style=args.prompt_style,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
            debug=args.debug,
            logger=logger,
            verbose=args.verbose,
            eval_base="eval_tmp",
            limit_prefix=limit_prefix,
            method_tag="iteration",
            dataset=args.dataset,
            variant=variant,
            model_tag=model_tag,
            time_logger=time_logger,
            num_workers=args.num_workers,
            sql_timeout=args.sql_timeout,
        )

        with time_logger.time('model_load'):
            evolve.setup()

        logger.info("Loading dataset...")
        with time_logger.time('dataset_load'):
            dataset = dataset_loader(**dataset_kwargs)
            dataset = apply_sharding(dataset, args.shard_id, args.num_shards, logger)

        run_grid_eval(args, evolve, dataset, M_values, time_logger, logger)

    elif args.method == "lineage":
        time_logger.set_method('lineage')

        mode_label = "Lineage-Evolve + Experience" if args.use_experience else "Lineage-Evolve"
        logger.section(f"{mode_label} (Critic-guided)")
        if args.critic_model and args.critic_model != args.model:
            logger.info(f"Dual model mode: generator={args.model}, critic={args.critic_model}")
        if args.use_experience:
            logger.info(f"Experience mode enabled (top_k={args.experience_top_k})")
        if len(M_values) > 1:
            logger.info(f"Multi-M mode: M = {M_values}")

        evolve = LineageEvolve(
            model_name=args.model,
            critic_model_name=args.critic_model,
            critic_tp_size=1,
            use_verifier=args.use_verifier,
            verifier_temperature=args.verifier_temperature,
            verifier_max_tokens=args.verifier_max_tokens,
            consistency_threshold=args.consistency_threshold,
            valid_ratio_threshold=args.valid_ratio_threshold,
            skip_evolve_if_consistent=not args.no_skip_consistent,
            force_evolve=args.force_evolve,
            none_supplement_ratio=args.none_supplement_ratio,
            max_candidates_per_target=args.max_candidates_per_target,
            gamma=args.gamma,
            consistency_weight=args.consistency_weight,
            ucb_kappa=args.ucb_kappa,
            consistency_conf_threshold=args.consistency_conf_threshold,
            min_active_ratio=args.min_active_ratio,
            use_linear_decay=args.use_linear_decay,
            temperature_start=args.temperature_start,
            temperature_end=args.temperature_end,
            temperature_default=args.temperature_default,
            score_offset=args.score_offset,
            # Experience mode
            use_experience=args.use_experience,
            experience_top_k=args.experience_top_k,
            # Verification SQL for multi-hop reasoning
            use_verification=args.use_verification,
            verification_top_k=args.verification_top_k,
            verification_temperature=args.verification_temperature,
            debug=args.debug,
            logger=logger,
            verbose=args.verbose,
            eval_base="eval_tmp",
            limit_prefix=limit_prefix,
            method_tag="lineage",
            dataset=args.dataset,
            variant=variant,
            model_tag=model_tag,
            tp_size=args.tp_size,
            dtype=args.dtype,
            seed=args.seed,
            time_logger=time_logger,
            num_workers=args.num_workers,
            sql_timeout=args.sql_timeout,
        )

        with time_logger.time('model_load'):
            evolve.setup()

        logger.info("Loading dataset...")
        with time_logger.time('dataset_load'):
            dataset = dataset_loader(**dataset_kwargs)
            dataset = apply_sharding(dataset, args.shard_id, args.num_shards, logger)

        run_grid_eval(args, evolve, dataset, M_values, time_logger, logger)


if __name__ == "__main__":
    main()
