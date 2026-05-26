"""
Self-Evolve (Unified V1/V2).

Key Design:
- Each iteration: Generate → Execute → Aggregate → Select
- No LLM-based scoring (unlike co-evolve)
- Selection based on execution results from FULL HISTORY (pool)

Selection Strategies:
- 'random': Uniform random sampling from pool (V1 behavior)
- 'exec_first': Prioritize valid execution results from pool (V2 behavior)

The Pool tracks all candidates with:
- created_iter: Earliest timestamp for proper evaluation
- count: Duplicate tracking for consistency analysis
- exec_info: Execution results for selection
"""

import os
import sys
import random
from typing import List, Dict, Any, Optional

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from base import generator
from memory.pool import Pool
from memory.selection import uniform_select, uniform_cluster_sampling
from base.code_exec import execute_to_pool, get_problem_log_idx

class SelfEvolve:
    """
    Generator-only Self-Evolve.

    Aggregation modes:
    - Full history (default): Select from all candidates in pool
    - Markovian: Select only from the most recent round

    Selection strategies:
    - 'random': Uniform random sampling
    - 'exec_first': Only select from valid (has_result=True) candidates
    """

    def __init__(
        self,
        args,
        logger,
        time_logger,
        limit_prefix: str = "",
        model_tag: str = "",
        method_tag: str = "self-evolve",
    ):
        """
        Initialize SelfEvolve from args object.

        Args:
            args: Parsed command-line arguments
            logger: Progress logger
            time_logger: Time logger
            limit_prefix: Prefix for limit (e.g., "limit10")
            model_tag: Model tag for logging
            method_tag: Method tag ("self-evolve" or "single_turn")
        """
        # Model
        self.model_name = args.model
        self.tp_size = args.tp_size
        self.dtype = args.dtype
        self.seed = args.seed

        # Strategy
        self.selection_strategy = args.selection_strategy
        self.markovian = getattr(args, 'markovian', False)
        self.prompt_style = getattr(args, 'prompt_style', 'no_exec')
        self.use_cluster_mode = getattr(args, 'use_cluster_mode', False)

        # Logging
        self.logger = logger
        self.time_logger = time_logger

        # Execution
        self.num_workers = args.num_workers
        self.sql_timeout = args.sql_timeout

        # Output / metadata
        self.verbose = args.verbose
        self.eval_base = "eval_tmp"
        self.limit_prefix = limit_prefix
        self.method_tag = method_tag
        self.dataset = args.dataset
        self.model_tag = model_tag
        self.variant = model_tag
        self.log_suffix = getattr(args, 'log_suffix', '')

        # Debug
        self.debug = args.debug
        self.m_suffix = ""  # Will be set by grid_eval for multi-M experiments

    def setup(self):
        """Initialize model and tokenizer."""
        from config import create_llm, get_backend

        self.tokenizer = None
        self.backend = get_backend()

        if self.backend != "openai":
            from transformers import AutoTokenizer

            tokenizer_kwargs = {
                "trust_remote_code": True,
                "local_files_only": True,
            }
            model_name_lower = self.model_name.lower()
            if "mistral" in model_name_lower or "ministral" in model_name_lower:
                tokenizer_kwargs["fix_mistral_regex"] = True

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                **tokenizer_kwargs,
            )

        # Unified LLM I/O logger
        from utils.logger.llm import LLMLogger
        if self.method_tag == "single_turn":
            base_log_dir = os.path.join('logs', 'single_turn', self.limit_prefix, self.dataset, self.model_tag)
            llm_log_dir = os.path.join(base_log_dir, 'llm') if self.debug else None
            exec_log_dir = os.path.join(base_log_dir, 'execution') if self.debug else None
        else:
            # Multi-turn logs are M-scoped and are assigned by grid_eval before each run.
            base_log_dir = None
            llm_log_dir = None
            exec_log_dir = None
        if base_log_dir and self.log_suffix:
            base_log_dir = os.path.join(base_log_dir, self.log_suffix)
            llm_log_dir = os.path.join(base_log_dir, 'llm') if self.debug else None
            exec_log_dir = os.path.join(base_log_dir, 'execution') if self.debug else None

        self.llm_logger = LLMLogger(
            log_dir=llm_log_dir,
            model_tag=self.model_tag,
            enabled=self.debug,
            tokenizer=getattr(self, 'tokenizer', None),
        )

        from utils.logger.execution import ExecutionLogger
        self.critic_logger = ExecutionLogger(
            log_dir=exec_log_dir,
            enabled=self.debug,
            model_tag=self.model_tag,
        )

        self.logger.info(f"Loading {self.backend} model: {self.model_name}")
        self.llm = create_llm(
            model_name=self.model_name,
            tp_size=self.tp_size,
            dtype=self.dtype,
            seed=self.seed,
        )

    def render_prompt(self, prompt: str, phase: str = "elicit"):
        """Render prompt with system prompt via chat template."""
        from base.llm_exec import render_prompt
        return render_prompt(prompt, phase)



    def select_candidates(
        self,
        candidates: List[Any],
        M: int,
        strategy: str = None,
        seed: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """
        Select M candidates using specified strategy.

        Strategies:
        - 'random': Uniform random sampling from all candidates
        - 'exec_first': Only select from valid candidates (has_result=True)

        With cluster mode enabled, selects M clusters instead of M candidates.

        Args:
            candidates: All candidates to select from
            M: Number to select (candidates or clusters depending on mode)
            strategy: Override selection strategy
            seed: Random seed

        Returns:
            Selected candidates or cluster representatives
        """
        strategy = strategy or self.selection_strategy

        if self.use_cluster_mode:
            return uniform_cluster_sampling(candidates, M, seed=seed, strategy=strategy)
        else:
            return uniform_select(candidates, M, strategy=strategy, seed=seed)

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
        Run single iteration-based evolution iteration.

        Flow:
        - Round 0: Elicit → Execute
        - Round 1+: Select M from pool → Build K//M prompts → Generate → Execute

        All candidates added to Pool with created_iter timestamp.

        Args:
            problems: List of problems
            K: Total candidates to generate
            M: Candidates per aggregation prompt
            temperature: Sampling temperature
            max_tokens: Max tokens
            iteration: Current iteration

        Returns:
            Updated problems
        """
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)

        # Initialize pools if not present
        for problem in problems:
            problem.use_cluster_mode = self.use_cluster_mode
            if problem.pool is None:
                problem.pool = Pool()

        # Reset execution logger for this iteration
        if self.debug:
            self.critic_logger.reset(suffix=f"{self.m_suffix}_round{iteration}")
            self.llm_logger.reset(suffix=self.m_suffix)

        if iteration == 0:
            # ===== Round 0: Initial generation =====
            self.logger.info(f"\n=== Round 0: Elicit (temp={temperature}) ===")

            requests = []
            for problem in problems:
                prompt = generator.build_elicit_prompt(
                    problem=problem,
                    render_prompt_fn=self.render_prompt
                )
                requests.append(prompt)

            self.logger.debug(f"\n=== First prompt example (ELICIT) ===")
            self.logger.debug(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
            self.logger.debug("=" * 50)

            self.logger.step(f"[LLM] Generating {K} candidates per problem (temp={temperature})...")
            from base.llm_exec import execute_with_generation_config
            request_problem_indices = [
                get_problem_log_idx(problem, i)
                for i, problem in enumerate(problems)
            ]
            outputs = execute_with_generation_config(
                self.llm, requests, n=K, temperature=temperature, max_tokens=max_tokens,
                time_logger=self.time_logger, phase='llm_elicit',
                extra_metadata={'K': K, 'iteration': iteration, 'stage': 'elicit'},
                llm_logger=self.llm_logger, llm_phase="elicit", iteration=iteration,
                problem_indices=request_problem_indices
            )

            all_responses = [[o.text for o in out.outputs] for out in outputs]

            self.logger.debug("\n=== First response example ===")
            if all_responses and all_responses[0]:
                self.logger.debug(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            self.logger.debug("=" * 50)

            # Execute and add to pool
            self.logger.step(f"[CPU] Executing SQL for {len(problems)} problems × {K} candidates...")
            self.time_logger.start('exec')
            execute_to_pool(
                problems=problems,
                responses_or_outputs=outputs,
                metadata=[
                    {
                        'prob_idx': i,
                        'local_problem_idx': i,
                        'problem_idx': get_problem_log_idx(problem, i),
                        'global_problem_idx': get_problem_log_idx(problem, i),
                        'role': 'elicit',
                        'stage': 'elicit',
                    }
                    for i, problem in enumerate(problems)
                ],
                source="elicit",
                iteration=iteration,
                sql_timeout=self.sql_timeout,
                num_workers=self.num_workers,
                exec_logger=self.critic_logger,
            )
            self.time_logger.stop('exec', {'phase': 'elicit', 'iteration': iteration, 'num_problems': len(problems), 'K': K})

            # Print stats
            first_pool = problems[0].pool
            self.logger.info(f"\n Round {iteration} complete: {first_pool.valid_size}/{first_pool.size} valid for first problem")

        else:
            # ===== Round 1+: Aggregation =====
            num_prompts = K  # 1 parent per prompt, K prompts total
            outputs_per_prompt = 1

            agg_mode = "Markovian (last round)" if self.markovian else "Full history (pool)"
            self.logger.info(f"\n=== Round {iteration}: {num_prompts} prompts × {outputs_per_prompt} outputs = {K} candidates ===")
            self.logger.info(f"Selection strategy: {self.selection_strategy} | Aggregation: {agg_mode}")

            # Build prompts for each problem
            self.time_logger.start('aggregation')
            all_requests = []
            request_metadata = []

            for prob_idx, problem in enumerate(problems):
                # Get candidates based on aggregation mode
                if self.markovian:
                    # Markovian: only use candidates from last round
                    source_candidates = problem.candidates
                else:
                    # Full history: use all candidates from pool
                    pool = problem.pool
                    source_candidates = list(pool.candidates) if pool and pool.size > 0 else []

                if not source_candidates:
                    # No candidates, use elicit prompt
                    for _ in range(num_prompts):
                        prompt = generator.build_elicit_prompt(
                            problem=problem,
                            render_prompt_fn=self.render_prompt
                        )
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)
                else:
                    for prompt_idx in range(num_prompts):
                        # Select M candidates for context, generate 1 response
                        sampled = self.select_candidates(source_candidates, M, seed=seed + prompt_idx)

                        # Determine method based on prompt_style
                        if self.prompt_style == 'no_exec':
                            method = "self-evolve_no_exec"
                        else:
                            method = "self-evolve_exec"

                        prompt = generator.build_aggregated_prompt(
                            problem=problem,
                            candidates=sampled,
                            render_prompt_fn=self.render_prompt,
                            method=method
                        )
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)

            self.time_logger.stop('aggregation', {'iteration': iteration, 'num_prompts': len(all_requests)})

            if all_requests:
                self.logger.debug(f"\n=== First prompt example (AGGREGATION) ===")
                self.logger.debug(all_requests[0])
                self.logger.debug("=" * 50)

            # Generate outputs
            self.logger.step(f"[LLM] Generating {len(all_requests)} prompts × {outputs_per_prompt} outputs...")

            from base.llm_exec import execute_with_generation_config
            aggregate_problem_indices = [
                get_problem_log_idx(problems[prob_idx], prob_idx)
                for prob_idx in request_metadata
            ]
            outputs = execute_with_generation_config(
                self.llm, all_requests, n=outputs_per_prompt, temperature=temperature, max_tokens=max_tokens,
                time_logger=self.time_logger, phase='llm_aggregate',
                extra_metadata={'iteration': iteration, 'M': M, 'stage': 'aggregate'},
                llm_logger=self.llm_logger, llm_phase="aggregate", iteration=iteration,
                problem_indices=aggregate_problem_indices
            )

            # Group outputs by problem as List[List[str]]
            all_responses = [[o.text for o in out.outputs] for out in outputs]

            # Group outputs by problem as List[List[str]]
            grouped_responses = [[] for _ in range(len(problems))]
            for output, prob_idx in zip(outputs, request_metadata):
                for out in output.outputs:
                    grouped_responses[prob_idx].append(out.text)

            # Execute and add to pool
            self.logger.step(f"[CPU] Executing SQL for {len(problems)} problems...")
            self.time_logger.start('exec')
            execute_to_pool(
                problems=problems,
                responses_or_outputs=outputs,
                metadata=[{'prob_idx': prob_idx, 'role': 'aggregate', 'stage': 'aggregate'} for prob_idx in request_metadata],
                source="aggregate",
                iteration=iteration,
                sql_timeout=self.sql_timeout,
                num_workers=self.num_workers,
                exec_logger=self.critic_logger,
            )
            total_candidates = sum(len(r) for r in grouped_responses)
            self.time_logger.stop('exec', {'phase': 'aggregate', 'iteration': iteration, 'num_problems': len(problems), 'num_candidates': total_candidates})

            # Print stats
            first_pool = problems[0].pool
            self.logger.info(f"\n Round {iteration} complete: {total_candidates} candidates, {first_pool.valid_size}/{first_pool.size} valid for first problem")

        # Export candidates for this iteration
        if self.debug:
            self.critic_logger.export_candidates_for_iteration(problems, iteration, M)

        return problems

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print self-evolve configuration."""
        agg_mode = "Markovian (last round only)" if self.markovian else "Full history (from pool)"
        selection_mode = "Cluster sampling" if self.use_cluster_mode else "Candidate sampling"
        self.logger.section("Self-Evolve Configuration:")
        self.logger.info(f"  Model: {self.model_name}")
        self.logger.info(f"  K (rollouts per iteration): {K}")
        self.logger.info(f"  M (samples for aggregation): {M}")
        self.logger.info(f"  T (total iterations): {T}")
        self.logger.info(f"  Aggregation: {agg_mode}")
        self.logger.info(f"  Selection: {selection_mode} ({self.selection_strategy})")
        self.logger.info(f"  Prompt style: {self.prompt_style}")
        self.logger.info(f"  Temperature: {temperature}")
        self.logger.info(f"  Top-p: {os.getenv('TTS2_TOP_P') or os.getenv('TTS2_GENERATION_TOP_P') or 1.0}")
        self.logger.info(f"  Exec timeout: {self.sql_timeout}s")
        self.logger.info(f"  Debug mode: {self.debug}")
        self.logger.info(f"  Verbose mode: {self.verbose}")
