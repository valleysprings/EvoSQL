"""
Iteration-Based Self-Evolve (Unified V1/V2).

Key Design:
- Each iteration: Generate → Execute → Aggregate → Select
- No LLM-based scoring (unlike lineage-evolve)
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

from prompt.inference import build_elicit_prompt
from base import generator
from memory.pool import Pool
from memory.selection import uniform_select
from memory.executor import execute_to_pool

class IterationEvolve:
    """
    Iteration-based Self-Evolve (unified V1/V2).

    Aggregation modes:
    - Full history (default): Select from all candidates in pool
    - Markovian: Select only from the most recent round

    Selection strategies:
    - 'random': Uniform random sampling
    - 'exec_first': Only select from valid (has_result=True) candidates
    """

    def __init__(
        self,
        model_name: str,
        # Selection strategy
        selection_strategy: str = 'exec_first',  # 'random' | 'exec_first'
        # Aggregation mode
        markovian: bool = False,  # True=only last round, False=full history
        # Prompt style
        prompt_style: str = 'exec',  # 'rsa' | 'exec'
        # Model / runtime
        tp_size: int = 1,
        dtype: str = "auto",
        seed: int = 42,
        # Logging
        logger=None,
        time_logger=None,
        # Execution
        num_workers: int = 4,
        sql_timeout: int = 30,
        # Output / metadata
        verbose: bool = False,
        eval_base: str = "eval_tmp",
        limit_prefix: str = "",
        method_tag: str = "iteration",
        dataset: str = "bird",
        variant: str = "origin",
        model_tag: str = "",
        # Debug
        debug: bool = False,
    ):
        self.model_name = model_name
        self.selection_strategy = selection_strategy
        self.markovian = markovian
        self.prompt_style = prompt_style

        # Model / runtime
        self.tp_size = tp_size
        self.dtype = dtype
        self.seed = seed

        # Logging
        self.logger = logger
        self.time_logger = time_logger

        # Execution
        self.num_workers = num_workers
        self.sql_timeout = sql_timeout

        # Output / metadata
        self.verbose = verbose
        self.eval_base = eval_base
        self.limit_prefix = limit_prefix
        self.method_tag = method_tag
        self.dataset = dataset
        self.variant = variant
        self.model_tag = model_tag

        # Debug
        self.debug = debug

    def setup(self):
        """Initialize model and tokenizer."""
        from transformers import AutoTokenizer
        from config import create_llm
        from utils.logger.llm_logger import LLMLogger

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            local_files_only=True
        )

        # Unified LLM I/O logger
        if self.method_tag == "single_turn":
            llm_log_dir = os.path.join('logs', 'single_turn', self.limit_prefix, self.dataset, self.variant)
        else:
            llm_log_dir = os.path.join('logs', 'multi_turn', self.limit_prefix, self.method_tag, self.dataset, self.variant)
        self.llm_logger = LLMLogger(
            log_dir=llm_log_dir if self.debug else None,
            model_tag=self.model_tag,
            enabled=self.debug,
        )

        from utils.logger.critic_logger import CriticLogger
        self.critic_logger = CriticLogger(
            log_dir=llm_log_dir if self.debug else None,
            enabled=self.debug,
            model_tag=self.model_tag,
        )

        self.logger.info(f"Loading model: {self.model_name}")
        self.llm = create_llm(
            model_name=self.model_name,
            tp_size=self.tp_size,
            dtype=self.dtype,
            seed=self.seed,
        )

    def render_prompt(self, prompt: str, phase: str = "elicit") -> str:
        """Render prompt with system prompt via chat template."""
        from prompt.system import (
            SQL_EXPERT_SYSTEM_ELICIT,
            SQL_EXPERT_SYSTEM_AGGREGATE,
            SQL_EXPERT_SYSTEM_CRITIC,
        )

        system_map = {
            "elicit": SQL_EXPERT_SYSTEM_ELICIT,
            "aggregate": SQL_EXPERT_SYSTEM_AGGREGATE,
            "critic": SQL_EXPERT_SYSTEM_CRITIC,
        }
        system_prompt = system_map.get(phase, SQL_EXPERT_SYSTEM_ELICIT)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _generate_with_vllm(
        self,
        prompts: List[str],
        K: int,
        temperature: float,
        max_tokens: int,
        phase: str = "generate",
        iteration: int = 0,
    ) -> List[List[str]]:
        """Generate K candidates for each prompt using vLLM."""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            n=K,
            temperature=temperature,
            max_tokens=max_tokens
        )

        # Time vLLM generation
        self.time_logger.start(f'vllm_{phase}')
        outputs = self.llm.generate(prompts, sampling_params)
        self.time_logger.stop(f'vllm_{phase}', {
            'num_prompts': len(prompts),
            'K': K,
            'iteration': iteration,
        })

        all_responses = []
        for output in outputs:
            responses = [o.text for o in output.outputs]
            all_responses.append(responses)

        # Log to LLM logger
        self.llm_logger.log(
            phase=phase,
            iteration=iteration,
            prompts=prompts,
            responses=all_responses,
            problem_indices=list(range(len(prompts))),
            sampling_params={'n': K, 'temperature': temperature, 'max_tokens': max_tokens},
        )

        return all_responses

    def build_prompt(
        self,
        problem: Dict,
        iteration: int,
        selected_candidates: Optional[List[Any]] = None,
        **kwargs
    ) -> str:
        """
        Build prompt based on iteration and prompt style.

        Args:
            problem: Problem dict
            iteration: Current iteration (0 = elicit, 1+ = aggregate)
            selected_candidates: Selected candidates for aggregation

        Returns:
            Formatted prompt
        """
        input_seq = problem.prompt

        if iteration == 0 or not selected_candidates:
            # First iteration: elicit prompt
            prompt = build_elicit_prompt(input_seq)
            phase = "elicit"
        else:
            # Subsequent iterations: aggregation prompt
            if self.prompt_style == 'rsa':
                # V1 style: just SQL strings (none_exec)
                prompt = generator.build_aggregated_prompt(
                    problem=problem,
                    candidates=selected_candidates,
                    render_prompt_fn=self.render_prompt,
                    method="iteration_none"
                )
                return prompt  # Already rendered
            else:
                # V2 style: candidates with exec info
                prompt = generator.build_aggregated_prompt(
                    problem=problem,
                    candidates=selected_candidates,
                    render_prompt_fn=self.render_prompt,
                    method="iteration_exec"
                )
                return prompt  # Already rendered

        instruction = problem.instruction
        if instruction:
            prompt += '\n\n' + instruction

        return self.render_prompt(prompt, phase=phase)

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

        Delegates to selection.uniform_select for implementation.

        Strategies:
        - 'random': Uniform random sampling from all candidates
        - 'exec_first': Only select from valid candidates (has_result=True)

        Args:
            candidates: All candidates to select from
            M: Number to select
            strategy: Override selection strategy
            seed: Random seed

        Returns:
            Selected candidates
        """
        strategy = strategy or self.selection_strategy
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
            if problem.pool is None:
                problem.pool = Pool()

        if iteration == 0:
            # ===== Round 0: Initial generation =====
            self.logger.info(f"\n=== Round 0: Elicit (temp={temperature}) ===")

            requests = []
            for problem in problems:
                prompt = self.build_prompt(problem, iteration, selected_candidates=None)
                requests.append(prompt)

            self.logger.debug(f"\n=== First prompt example (ELICIT) ===")
            self.logger.debug(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
            self.logger.debug("=" * 50)

            self.logger.step(f"[vLLM] Generating {K} candidates per problem (temp={temperature})...")
            all_responses = self._generate_with_vllm(
                requests, K, temperature, max_tokens,
                phase="elicit", iteration=iteration
            )

            self.logger.debug("\n=== First response example ===")
            if all_responses and all_responses[0]:
                self.logger.debug(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            self.logger.debug("=" * 50)

            # Execute and add to pool
            self.logger.step(f"[CPU] Executing SQL for {len(problems)} problems × {K} candidates...")
            self.time_logger.start('exec')
            execute_to_pool(
                problems=problems,
                responses_or_outputs=all_responses,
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
            num_prompts = K // M
            outputs_per_prompt = M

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
                        prompt = self.build_prompt(problem, iteration, selected_candidates=None)
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)
                else:
                    for prompt_idx in range(num_prompts):
                        # Select M candidates using strategy
                        sampled = self.select_candidates(source_candidates, M, seed=seed + prompt_idx)
                        prompt = self.build_prompt(problem, iteration, selected_candidates=sampled)
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)

            self.time_logger.stop('aggregation', {'iteration': iteration, 'num_prompts': len(all_requests)})

            if all_requests:
                self.logger.debug(f"\n=== First prompt example (AGGREGATION) ===")
                self.logger.debug(all_requests[0])
                self.logger.debug("=" * 50)

            # Generate outputs
            self.logger.step(f"[vLLM] Generating {len(all_requests)} prompts × {outputs_per_prompt} outputs...")
            from vllm import SamplingParams
            sampling_params = SamplingParams(
                n=outputs_per_prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )
            self.time_logger.start('vllm_aggregate')
            outputs = self.llm.generate(all_requests, sampling_params)
            self.time_logger.stop('vllm_aggregate', {'iteration': iteration, 'num_prompts': len(all_requests), 'M': outputs_per_prompt})

            # Log LLM call
            all_responses = [[o.text for o in out.outputs] for out in outputs]
            self.llm_logger.log(
                phase="aggregate",
                iteration=iteration,
                prompts=all_requests,
                responses=all_responses,
                sampling_params={'n': outputs_per_prompt, 'temperature': temperature, 'max_tokens': max_tokens},
            )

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
                responses_or_outputs=grouped_responses,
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

        return problems

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print iteration-evolve configuration."""
        agg_mode = "Markovian (last round only)" if self.markovian else "Full history (from pool)"
        self.logger.section("Iteration-Based Self-Evolve Configuration:")
        self.logger.info(f"  Model: {self.model_name}")
        self.logger.info(f"  K (rollouts per iteration): {K}")
        self.logger.info(f"  M (samples for aggregation): {M}")
        self.logger.info(f"  T (total iterations): {T}")
        self.logger.info(f"  Aggregation: {agg_mode}")
        self.logger.info(f"  Selection strategy: {self.selection_strategy}")
        self.logger.info(f"  Prompt style: {self.prompt_style}")
        self.logger.info(f"  Temperature: {temperature}")
        self.logger.info(f"  Exec timeout: {self.sql_timeout}s")
        self.logger.info(f"  Debug mode: {self.debug}")
        self.logger.info(f"  Verbose mode: {self.verbose}")
