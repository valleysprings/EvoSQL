"""
Iteration-Based Self-Evolve (Unified V1/V2).

Key Design:
- Each iteration: Generate → Execute → Aggregate → Select
- No LLM-based scoring (unlike lineage-evolve)
- Selection based on execution results from FULL HISTORY (pool)

Selection Strategies:
- 'random': Uniform random sampling from pool (V1 behavior)
- 'exec_first': Prioritize valid execution results from pool (V2 behavior)

The ProblemState tracks all candidates with:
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

from multi_turn.prompt import build_elicit_prompt
from multi_turn.prompt.iteration_prompts import none_exec_aggregate, exec_aggregate
from multi_turn.base.base_evolve import BaseSelfEvolve
from multi_turn.base.candidate_pool import ProblemState
from multi_turn.base.candidate_selection import uniform_select

class IterationEvolve(BaseSelfEvolve):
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
        **kwargs
    ):
        """
        Initialize iteration-based self-evolve.

        Args:
            model_name: Model path
            selection_strategy: How to select candidates for aggregation
                - 'random': Uniform random sampling
                - 'exec_first': Only select from valid candidates (has_result=True)
            markovian: If True, only select from last round; False=full history
            prompt_style: Prompt template style ('rsa' or 'exec')
            **kwargs: Additional args passed to base (includes sql_timeout, num_workers)
        """
        super().__init__(model_name, **kwargs)
        self.selection_strategy = selection_strategy
        self.markovian = markovian
        self.prompt_style = prompt_style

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
        question = problem['orig_prompt']

        if iteration == 0 or not selected_candidates:
            # First iteration: elicit prompt
            prompt = build_elicit_prompt(question)
            phase = "elicit"
        else:
            # Subsequent iterations: aggregation prompt
            if self.prompt_style == 'rsa':
                # V1 style: just SQL strings
                sqls = [
                    c.get('sql', c) if isinstance(c, dict) else c
                    for c in selected_candidates
                ]
                prompt = none_exec_aggregate(question, sqls)
            else:
                # V2 style: candidates with exec info
                prompt = exec_aggregate(question, selected_candidates)
            phase = "aggregate"

        instruction = problem.get('instruction', '')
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

        All candidates added to ProblemState with created_iter timestamp.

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
            if 'pool' not in problem:
                problem['pool'] = ProblemState()
            if 'state' not in problem:
                problem['state'] = problem['pool']  # state and pool are the same now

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
            all_responses = self.generate_candidates(
                requests, K, temperature, max_tokens,
                phase="elicit", iteration=iteration
            )

            self.logger.debug("\n=== First response example ===")
            if all_responses and all_responses[0]:
                self.logger.debug(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            self.logger.debug("=" * 50)

            # Batch execute all candidates
            self.logger.step(f"[CPU] Executing SQL for {len(problems)} problems × {K} candidates...")
            batch_inputs = [(p.get('db_path'), resps) for p, resps in zip(problems, all_responses)]
            self.time_logger.start('exec')
            batch_results = self.execute_batch(batch_inputs, timeout=self.sql_timeout, num_workers=self.num_workers)
            self.time_logger.stop('exec', {'phase': 'elicit', 'iteration': iteration, 'num_problems': len(problems), 'K': K})

            # Distribute results and add to pool
            for problem, responses, exec_infos in zip(problems, all_responses, batch_results):
                candidates = []
                for resp, exec_info in zip(responses, exec_infos):
                    cand = {
                        'sql': exec_info.get('sql', ''),
                        'raw_response': resp,
                        'exec_info': exec_info,
                        'created_iter': iteration,
                        'source': 'elicit',
                    }
                    candidates.append(cand)

                # Update pool (candidates added with deduplication)
                problem['candidates'] = candidates

                # Add to state/pool
                state = problem.get('state')
                if state:
                    state.add_candidates(iteration, candidates, add_to_pool=True, source='elicit')
                else:
                    pool = problem.get('pool')
                    for cand in candidates:
                        pool.add(cand)

            # Print stats
            first_cands = problems[0]['candidates']
            valid = sum(1 for c in first_cands if c['exec_info'].get('syntax_valid') and c['exec_info'].get('has_result'))
            self.logger.info(f"\n Round {iteration} complete: {valid}/{len(first_cands)} valid for first problem")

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
                    source_candidates = problem.get('candidates', [])
                else:
                    # Full history: use all candidates from pool
                    pool = problem.get('pool')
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

            # Log vLLM call
            all_responses = [[o.text for o in out.outputs] for out in outputs]
            self.vllm_logger.log_call(
                phase="aggregate",
                prompts=all_requests,
                responses=all_responses,
                sampling_params={'n': outputs_per_prompt, 'temperature': temperature, 'max_tokens': max_tokens},
                iteration=iteration
            )

            # Group outputs by problem
            problem_responses = {i: [] for i in range(len(problems))}
            for output, prob_idx in zip(outputs, request_metadata):
                for out in output.outputs:
                    problem_responses[prob_idx].append(out.text)

            # Batch execute
            self.logger.step(f"[CPU] Executing SQL for {len(problems)} problems...")
            batch_inputs = [(problems[i].get('db_path'), problem_responses[i]) for i in range(len(problems))]
            self.time_logger.start('exec')
            batch_results = self.execute_batch(batch_inputs, timeout=self.sql_timeout, num_workers=self.num_workers)
            total_candidates = sum(len(r) for r in problem_responses.values())
            self.time_logger.stop('exec', {'phase': 'aggregate', 'iteration': iteration, 'num_problems': len(problems), 'num_candidates': total_candidates})

            # Distribute results
            for prob_idx, problem in enumerate(problems):
                responses = problem_responses[prob_idx]
                exec_infos = batch_results[prob_idx]
                candidates = []
                for resp, exec_info in zip(responses, exec_infos):
                    cand = {
                        'sql': exec_info.get('sql', ''),
                        'raw_response': resp,
                        'exec_info': exec_info,
                        'created_iter': iteration,
                        'source': 'aggregate',
                    }
                    candidates.append(cand)

                problem['candidates'] = candidates

                state = problem.get('state')
                if state:
                    state.add_candidates(iteration, candidates, add_to_pool=True, source='aggregate')
                else:
                    pool = problem.get('pool')
                    for cand in candidates:
                        pool.add(cand)

            # Print stats
            total_generated = sum(len(r) for r in problem_responses.values())
            first_cands = problems[0]['candidates']
            valid = sum(1 for c in first_cands if c['exec_info'].get('syntax_valid') and c['exec_info'].get('has_result'))
            self.logger.info(f"\n Round {iteration} complete: {total_generated} candidates, {valid}/{len(first_cands)} valid for first problem")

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
