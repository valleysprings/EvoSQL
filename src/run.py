"""
Self-evolve for SQL generation task.

Usage:
    python src/run.py \
        --model models/qwen3-30b \
        --dataset spider \
        --output results/self-evolve-sql/qwen3-30b \
        --K 8 --M 4 --T 5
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

# Import multi-turn evolve modules
from variants.self_evolve import SelfEvolve
from variants.co_evolve import CoEvolve
from memory.pool import Pool

# Import dataset loaders
from utils.preprocess.dataloader import get_dataset_loader

# Import argument parser
from utils.parser.args import parse_args

# Import centralized config
from config import create_llm, get_vllm_config

# Import loggers
from utils.logger import TimeLogger, ProgressLogger, set_global_time_logger

# Import grid evaluation functions
from utils.eval.grid_eval import run_grid_eval, _run_evolve_on_data

# Record import time
_import_duration = _time.time() - _import_start



def main():
    args = parse_args()

    # Set enable_thinking override if provided via command line
    if args.enable_thinking is not None:
        from config import set_enable_thinking_override
        set_enable_thinking_override(args.enable_thinking)

    # Select dataset loader
    dataset_loader = get_dataset_loader(args.dataset)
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

    # Early exit for eval-only mode
    if args.eval_only:
        logger.info("Eval-only mode: skipping model loading and inference")
        eval_K_values = [int(k.strip()) for k in args.eval_K_values.split(',')]
        from utils.eval.grid_eval import run_grid_search_evaluation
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
        return

    # Run based on method
    if args.method == "single":
        # Single turn is just T=1 iteration with no evolution
        time_logger.set_method('single')
        logger.section("Single-Turn Text2SQL (T=1)")
        logger.info(f"K: {args.K} candidates")

        # Use self-evolve engine with T=1
        evolve = SelfEvolve(
            args=args,
            logger=logger,
            time_logger=time_logger,
            limit_prefix=limit_prefix,
            model_tag=model_tag,
            method_tag="single_turn",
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

    elif args.method == "self-evolve":
        time_logger.set_method('self-evolve')

        # Infer selection strategy from prompt style
        selection_strategy = "random" if args.prompt_style == "no_exec" else "exec_first"
        agg_mode = "Markovian (last round)" if args.markovian else "Full history"

        logger.section("Self-Evolve")
        logger.info(f"Prompt style: {args.prompt_style} (selection: {selection_strategy})")
        logger.info(f"Aggregation: {agg_mode}")
        if len(M_values) > 1:
            logger.info(f"Multi-M mode: M = {M_values}")

        prompt_style = getattr(args, 'prompt_style', 'exec')
        method_tag = f"self-evolve_{prompt_style}" if prompt_style else "self-evolve"

        evolve = SelfEvolve(
            args=args,
            logger=logger,
            time_logger=time_logger,
            limit_prefix=limit_prefix,
            model_tag=model_tag,
            method_tag=method_tag,
        )

        with time_logger.time('model_load'):
            evolve.setup()

        logger.info("Loading dataset...")
        with time_logger.time('dataset_load'):
            dataset = dataset_loader(**dataset_kwargs)
            dataset = apply_sharding(dataset, args.shard_id, args.num_shards, logger)

        run_grid_eval(args, evolve, dataset, M_values, time_logger, logger)

    elif args.method == "co-evolve":
        time_logger.set_method('co-evolve')

        mode_label = "Co-Evolve + Experience" if args.use_experience else "Co-Evolve"
        logger.section(f"{mode_label} (Critic-guided)")
        if args.critic_model and args.critic_model != args.model:
            logger.info(f"Dual model mode: generator={args.model}, critic={args.critic_model}")
        if args.use_experience:
            logger.info(f"Experience mode enabled (top_k={args.experience_top_k})")
        if args.training:
            teacher_mode = "gold+env" if args.use_gold_answer_for_teacher else "env-only"
            logger.info(f"Training mode enabled (teacher feedback: {teacher_mode})")
        if len(M_values) > 1:
            logger.info(f"Multi-M mode: M = {M_values}")

        co_evolve_method_tag = "co-evolve-gold" if args.use_gold_answer_for_teacher else "co-evolve"
        evolve = CoEvolve(
            args=args,
            logger=logger,
            time_logger=time_logger,
            limit_prefix=limit_prefix,
            model_tag=model_tag,
            method_tag=co_evolve_method_tag,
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
