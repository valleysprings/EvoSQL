"""
Abstract Base Class for Self-Evolve.

All self-evolve variants should inherit from this class
and implement the abstract methods.
"""

import os
import json
import random
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Callable
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import sys
# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from config import create_llm
from utils.logger import VLLMDebugLogger, CriticLogger, ExecLogger, TimeLogger, ProgressLogger
from utils.parser.llm import (
    extract_sql_from_response,
    get_exec_status_string,
)
from utils.eval.sql_execution import (
    execute_sql_check,
    execute_candidates_parallel,
    execute_candidates_batch,
    DEFAULT_NUM_WORKERS,
    DEFAULT_TIMEOUT,
)


def load_latest_checkpoint(checkpoint_dir: str):
    """Load the most recent checkpoint from directory."""
    import pickle
    from pathlib import Path

    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        return None, -1

    # Find all checkpoint files
    checkpoint_files = sorted(checkpoint_path.glob("iter_*.pkl"))
    if not checkpoint_files:
        return None, -1

    # Load the latest one
    latest = checkpoint_files[-1]
    iteration = int(latest.stem.split("_")[-1])

    with open(latest, 'rb') as f:
        problems = pickle.load(f)

    return problems, iteration


def save_checkpoint(problems: list, checkpoint_dir: str, iteration: int):
    """Save checkpoint to directory."""
    import pickle
    from pathlib import Path

    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    filename = checkpoint_path / f"iter_{iteration}.pkl"
    with open(filename, 'wb') as f:
        pickle.dump(problems, f)


class BaseSelfEvolve(ABC):
    """
    Abstract base class for self-evolve implementations.

    Provides common infrastructure:
    - Model loading
    - Dataset initialization
    - Checkpoint management
    - Main loop structure

    Subclasses must implement:
    - build_prompt(): Build prompt for current iteration
    - select_candidates(): Select candidates for next iteration
    - run_iteration(): Execute single iteration logic
    """

    def __init__(
        self,
        model_name: str,
        tp_size: int = 4,
        dtype: str = "bfloat16",
        seed: int = 1234,
        debug: bool = False,
        verbose: bool = True,
        # Path components for logging
        eval_base: str = "eval_tmp",
        limit_prefix: str = "full",
        method_tag: str = "lineage",
        dataset: str = "bird",
        variant: str = "origin",
        model_tag: str = None,
        time_logger: TimeLogger = None,
        num_workers: int = DEFAULT_NUM_WORKERS,
        sql_timeout: int = DEFAULT_TIMEOUT,
        **kwargs
    ):
        """
        Initialize base self-evolve.

        Args:
            model_name: Model path or name
            tp_size: Tensor parallel size
            dtype: Model dtype
            seed: Random seed
            debug: Enable debug logging
            verbose: Print progress messages to console
            eval_base: Base directory for outputs (e.g., eval_tmp)
            limit_prefix: Limit prefix (e.g., limit200, full)
            method_tag: Method tag (e.g., lineage, iteration)
            dataset: Dataset name (e.g., bird, spider-dev)
            variant: Variant tag (e.g., origin, grpo)
            model_tag: Model tag for log filename
            time_logger: TimeLogger instance for timing
            num_workers: Number of parallel workers for SQL execution
            sql_timeout: Timeout per SQL query in seconds
        """
        self.model_name = model_name
        self.tp_size = tp_size
        self.dtype = dtype
        self.seed = seed
        self.debug = debug
        self.verbose = verbose

        # SQL execution parameters
        self.num_workers = num_workers
        self.sql_timeout = sql_timeout

        # Will be initialized in setup()
        self.tokenizer = None
        self.llm = None

        # Build log paths: eval_base/{subdir}/{limit_prefix}/{version}/{model_tag}/{variant}/{dataset}/
        # Matches shell script format: eval_tmp/inference/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}
        def _make_log_dir(subdir):
            if not debug or not eval_base:
                return None
            return os.path.join(eval_base, subdir, limit_prefix, method_tag, model_tag, variant, dataset)

        # Model tag for log filename (extract from model_name if not provided)
        if model_tag is None:
            model_tag = os.path.basename(model_name.rstrip('/'))

        self.vllm_logger = VLLMDebugLogger(_make_log_dir('interaction'), enabled=debug, model_tag=model_tag)
        self.critic_logger = CriticLogger(_make_log_dir('critic'), enabled=debug, model_tag=model_tag)
        self.exec_logger = ExecLogger(_make_log_dir('exec'), enabled=debug, model_tag=model_tag)

        # Progress logger (verbose controls console, debug controls file)
        # Output dir for inference results
        self.output_dir = os.path.join(eval_base, 'inference', limit_prefix, method_tag, model_tag, variant, dataset) if eval_base else None
        self.logger = ProgressLogger(
            verbose=verbose,
            debug=debug,
            log_dir=self.output_dir,
        )

        # Time logger (always enabled by default)
        self.time_logger = time_logger or TimeLogger(enabled=False)

        # Store extra kwargs for subclasses
        self.kwargs = kwargs

    def setup(self):
        """Initialize model and tokenizer."""

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            local_files_only=True
        )

        self.llm = create_llm(
            model_name=self.model_name,
            tp_size=self.tp_size,
            dtype=self.dtype,
            seed=self.seed
        )

    def initialize_problems(self, dataset: List[Dict]) -> List[Dict]:
        """
        Initialize problems from dataset.

        Args:
            dataset: Raw dataset list

        Returns:
            Initialized problems list
        """
        problems = []
        from memory.pool import ProblemState
        for row in dataset:
            state = ProblemState.from_problem(row)
            problem = {
                'orig_prompt': row['prompt'],
                'ground_truth': row['ground_truth'],
                'db_path': row.get('db_path'),
                'instruction': row.get('instruction', ''),
                'db_id': row.get('db_id', ''),
                'question': row.get('question', ''),
                'gold_sql': row.get('gold_sql', ''),
                'candidate_history': [],
                'candidates': [],
                'state': state,                   # ProblemState (unified pool + state)
                'pool': state,                    # alias for backward compat
                'all_candidates': [],             # full chronological list for eval
            }
            # Allow subclasses to add extra fields
            problem.update(self.get_extra_problem_fields(row))
            problems.append(problem)
        return problems

    def get_extra_problem_fields(self, row: Dict) -> Dict:
        """
        Get extra fields to add to problem dict.
        Subclasses can override to add variant-specific fields.

        Args:
            row: Raw dataset row

        Returns:
            Dict of extra fields
        """
        return {}

    # ------------------------------------------------------------------
    # Persistent/eval snapshot helpers
    # ------------------------------------------------------------------
    def refresh_eval_view(self, problems: List[Dict], iter_cutoff: int):
        """
        For each problem, set eval_candidates to candidates generated on or before iter_cutoff.

        This ensures evaluation at iteration t does not see SQL generated in later rounds.
        """
        for problem in problems:
            state = problem.get('state')
            pool = problem.get('pool')
            if state:
                problem['eval_candidates'] = state.get_top_k(k=problem.get('K_eval', 16), t=iter_cutoff, valid_only=False)
            elif pool:
                problem['eval_candidates'] = pool.get_by_iter_leq(iter_cutoff, valid_only=False)
            else:
                # Fallback: use history up to cutoff
                hist = problem.get('candidate_history', [])
                flattened = []
                for idx, round_cands in enumerate(hist):
                    if idx <= iter_cutoff:
                        flattened.extend(round_cands)
                problem['eval_candidates'] = flattened

    @abstractmethod
    def build_prompt(
        self,
        problem: Dict,
        iteration: int,
        **kwargs
    ) -> str:
        """
        Build prompt for a problem at given iteration.

        Args:
            problem: Problem dict
            iteration: Current iteration number
            **kwargs: Additional arguments

        Returns:
            Formatted prompt string
        """
        pass

    @abstractmethod
    def select_candidates(
        self,
        candidates: List[Dict],
        M: int,
        **kwargs
    ) -> List[Dict]:
        """
        Select top M candidates for next iteration.

        Args:
            candidates: All candidates with execution info
            M: Number to select
            **kwargs: Additional arguments

        Returns:
            Selected candidates
        """
        pass

    @abstractmethod
    def run_iteration(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
        **kwargs
    ) -> List[Dict]:
        """
        Run single iteration of self-evolve.

        Args:
            problems: List of problems
            K: Number of candidates to generate
            M: Number to select for next iteration
            temperature: Sampling temperature
            max_tokens: Max tokens per generation
            iteration: Current iteration number
            **kwargs: Additional arguments

        Returns:
            Updated problems
        """
        pass

    def generate_candidates(
        self,
        requests: List[str],
        K: int,
        temperature: float,
        max_tokens: int,
        phase: str = "generate",
        iteration: int = 0,
    ) -> List[List[str]]:
        """
        Generate K candidates for each request using vLLM.

        Args:
            requests: List of prompts
            K: Number of candidates per prompt
            temperature: Sampling temperature
            max_tokens: Max tokens per generation
            phase: Phase name for debug logging (e.g., "elicit", "mutation", "scoring")
            iteration: Current iteration for debug logging

        Returns:
            List of candidate lists (one per request)
        """
        sampling_params = SamplingParams(
            n=K,
            temperature=temperature,
            max_tokens=max_tokens
        )

        # Time vLLM generation
        self.time_logger.start(f'vllm_{phase}')
        outputs = self.llm.generate(requests, sampling_params)
        self.time_logger.stop(f'vllm_{phase}', {
            'num_prompts': len(requests),
            'K': K,
            'iteration': iteration,
        })

        all_responses = []
        for output in outputs:
            responses = [o.text for o in output.outputs]
            all_responses.append(responses)

        # Log to debug file if enabled
        self.vllm_logger.log_call(
            phase=phase,
            prompts=requests,
            responses=all_responses,
            sampling_params={'n': K, 'temperature': temperature, 'max_tokens': max_tokens},
            iteration=iteration
        )

        return all_responses

    def evolve_loop(
        self,
        dataset_loader: Callable,
        output_dir: str,
        data_source: str = "spider",
        K: int = 8,
        M: int = 4,
        T: int = 5,
        temperature: float = 1.0,
        max_tokens: int = 2048,
        resume: bool = False,
        **dataset_kwargs
    ) -> List[Dict]:
        """
        Main evolution loop.

        Args:
            dataset_loader: Function to load dataset
            output_dir: Output directory
            data_source: Dataset name ('spider' or 'bird')
            K: Candidates per iteration
            M: Selected for next iteration
            T: Total iterations
            temperature: Sampling temperature
            max_tokens: Max tokens
            resume: Resume from latest checkpoint in output_dir/checkpoints
            **dataset_kwargs: Dataset loader kwargs

        Returns:
            Final problems list
        """
        # Setup
        random.seed(self.seed)
        np.random.seed(self.seed)

        # Initialize model
        self.setup()

        # Load dataset
        print("Loading dataset...")
        dataset = dataset_loader(**dataset_kwargs)

        # Initialize problems
        problems = self.initialize_problems(dataset)

        # Setup output directories
        os.makedirs(output_dir, exist_ok=True)
        checkpoint_dir = os.path.join(output_dir, 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        metrics_file = os.path.join(output_dir, 'metrics.jsonl')

        # Resume logic (optional)
        start_iter = 0
        if resume:
            loaded_problems, last_iter = load_latest_checkpoint(checkpoint_dir)
            if loaded_problems is not None:
                problems = loaded_problems
                start_iter = last_iter + 1
                print(f"Resuming from iteration {start_iter}")

        # Print config
        self.print_config(K, M, T, temperature, max_tokens)

        # Store eval K default per problem
        for p in problems:
            p.setdefault('K_eval', K)

        # Main loop
        for iteration in range(start_iter, T):
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}/{T-1}")
            print(f"{'='*60}")

            # Run iteration (implemented by subclass)
            problems = self.run_iteration(
                problems=problems,
                K=K,
                M=M,
                temperature=temperature,
                max_tokens=max_tokens,
                iteration=iteration,
                **self.kwargs
            )

            # Refresh per-iteration evaluation view: only candidates generated up to current iteration
            self.refresh_eval_view(problems, iter_cutoff=iteration)

            # Save checkpoint for potential resume
            save_checkpoint(problems, checkpoint_dir, iteration)

            # Log metrics
            metrics = {
                'iteration': iteration,
                'K': K,
                'M': M,
                'n_problems': len(problems),
            }
            with open(metrics_file, 'a') as f:
                f.write(json.dumps(metrics) + '\n')

            print(f"Iteration {iteration} completed")

        # Export results
        output_json = os.path.join(output_dir, f'{data_source}_self_evolve_results.json')
        self.export_results(problems, output_json, data_source)

        print(f"\n{'='*60}")
        print(f"{self.__class__.__name__} Complete!")
        print(f"Results saved to: {output_dir}")
        print(f"{'='*60}\n")

        return problems

    def print_config(
        self,
        K: int,
        M: int,
        T: int,
        temperature: float,
        max_tokens: int
    ):
        """Print configuration."""
        print(f"\n{'='*60}")
        print(f"{self.__class__.__name__} Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  K (candidates per iteration): {K}")
        print(f"  M (selected for next): {M}")
        print(f"  T (total iterations): {T}")
        print(f"  Temperature: {temperature}")
        print(f"  Max tokens: {max_tokens}")
        print(f"{'='*60}\n")

    def export_results(
        self,
        problems: List[Dict],
        output_file: str,
        data_source: str = 'spider',
    ):
        """
        Export results to JSON format.

        Args:
            problems: List of problems with candidates
            output_file: Output file path
            data_source: Dataset name
        """
        import re

        results = []
        for problem in problems:
            db_id = problem.get('db_id', '')
            question = problem.get('question', '')

            # Get final candidates
            final_candidates = self.get_final_candidates(problem)

            # Extract SQL and exec_info from each candidate
            extracted_sqls = []
            exec_infos = []
            for cand in final_candidates:
                try:
                    if isinstance(cand, dict):
                        text = cand.get('raw_response', cand.get('sql', ''))
                        exec_info = cand.get('exec_info', {})
                    else:
                        text = str(cand)
                        exec_info = {}
                    sql = extract_sql_from_response(text)
                    extracted_sqls.append(sql)
                    exec_infos.append(exec_info)
                except Exception as e:
                    print(f"Warning: Failed to extract SQL: {e}")
                    extracted_sqls.append("")
                    exec_infos.append({})

            # Use first valid SQL as the main query
            query = next((sql for sql in extracted_sqls if sql), "")

            result_entry = {
                "db_id": db_id,
                "query": query,
                "question": question,
                "pred_sqls": extracted_sqls,
                "exec_infos": exec_infos,
            }

            if 'gold_sql' in problem:
                result_entry['gold_sql'] = problem['gold_sql']

            results.append(result_entry)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"Exported {len(results)} results to: {output_file}")

    def get_final_candidates(self, problem: Dict) -> List[Any]:
        """
        Get final candidates for export.
        Subclasses can override to customize.

        Args:
            problem: Problem dict

        Returns:
            List of final candidates
        """
        # Default: get from candidate_history or candidates
        candidate_history = problem.get('candidate_history', [])
        if candidate_history:
            return self.flatten_history(candidate_history)
        return problem.get('candidates', [])

    # ==========================================
    # Utility methods (available to subclasses)
    # ==========================================

    @staticmethod
    def extract_sql(response: str) -> str:
        """Extract SQL from response."""
        return extract_sql_from_response(response)

    @staticmethod
    def execute_sql(db_path: str, sql: str, timeout: float = 30.0) -> Dict:
        """Execute SQL and return result."""
        return execute_sql_check(db_path, sql, timeout)

    @staticmethod
    def execute_parallel(candidates: List[str], db_path: str, **kwargs) -> List[Dict]:
        """Execute candidates in parallel."""
        return execute_candidates_parallel(candidates, db_path, **kwargs)

    @staticmethod
    def execute_batch(
        problems_candidates: List[tuple],
        timeout: float = DEFAULT_TIMEOUT,
        num_workers: int = DEFAULT_NUM_WORKERS
    ) -> List[List[Dict]]:
        """
        Execute candidates for multiple problems in a single batch.

        This is the preferred method for batch execution as it only creates
        the process pool once for all problems.

        Args:
            problems_candidates: List of (db_path, candidates_list) tuples
            timeout: Per-query timeout in seconds
            num_workers: Number of parallel workers

        Returns:
            List of result lists, one per problem (same order as input)
        """
        return execute_candidates_batch(problems_candidates, timeout, num_workers)

    @staticmethod
    def get_status_string(exec_info: Dict) -> str:
        """Get execution status string."""
        return get_exec_status_string(exec_info)

    def render_prompt(self, prompt: str, use_system_prompt: bool = True, phase: str = "elicit") -> str:
        """
        Apply chat template to prompt.

        Args:
            prompt: User message content
            use_system_prompt: Whether to include system prompt
            phase: "elicit" for initial generation, "aggregate" for refinement, "critic" for scoring

        Returns:
            Formatted prompt string with chat template applied
        """
        from prompt import SQL_EXPERT_SYSTEM_ELICIT, SQL_EXPERT_SYSTEM_AGGREGATE, SQL_EXPERT_SYSTEM_CRITIC

        if use_system_prompt:
            if phase == "elicit":
                system_prompt = SQL_EXPERT_SYSTEM_ELICIT
            elif phase == "critic":
                system_prompt = SQL_EXPERT_SYSTEM_CRITIC
            else:  # aggregate
                system_prompt = SQL_EXPERT_SYSTEM_AGGREGATE
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        else:
            messages = [{"role": "user", "content": prompt}]

        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    @staticmethod
    def manage_history(history: List, new: List, window: int) -> List:
        """Manage context window with inline logic (context module removed)."""
        if window == 1:
            return [new]
        if window == -1:
            return history + [new]
        if window <= 0:
            return history + [new]
        updated = history + [new]
        return updated[-window:]

    @staticmethod
    def flatten_history(history: List) -> List:
        """Flatten candidate history with SQL deduplication."""
        flat = []
        seen = set()
        for round_cands in history:
            for cand in round_cands:
                sql_text = ''
                if isinstance(cand, dict):
                    sql_text = cand.get('sql', cand.get('raw_response', ''))
                else:
                    sql_text = str(cand)
                norm = ' '.join(sql_text.lower().split()) if sql_text else ''
                if norm and norm in seen:
                    continue
                if norm:
                    seen.add(norm)
                flat.append(cand)
        return flat

    @staticmethod
    def sample_candidates(candidates: List, M: int, seed: int = None) -> List:
        """Uniformly sample candidates (wrapper kept for API compatibility)."""
        rng = random.Random(seed)
        if len(candidates) <= M:
            return candidates
        return rng.sample(candidates, M)
