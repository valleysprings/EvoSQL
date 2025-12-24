"""
RSA (Random Sample Aggregation) Self-Evolve.

This is the baseline implementation:
- First iteration: elicit prompt (generate from scratch)
- Subsequent iterations: aggregation prompt with sampled candidates
- Random uniform sampling for candidate selection
- Executes SQL and records exec_info for fast evaluation
"""

import os
import sys
from typing import List, Dict, Any, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from self_evolve.base.base_evolve import BaseSelfEvolve

# Import prompt from centralized prompt module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
from prompt import build_elicit_prompt, build_rsa_aggregate_prompt as aggregate_prompt

# Default execution timeout
DEFAULT_EXEC_TIMEOUT = 30.0


class RSASelfEvolve(BaseSelfEvolve):
    """
    RSA (Random Sample Aggregation) implementation.

    Simple baseline that uses:
    - Elicit prompt for first iteration
    - Aggregation prompt with randomly sampled candidates for subsequent iterations
    - Records exec_info for each candidate (enables fast evaluation)
    """

    def __init__(
        self,
        model_name: str,
        context_window: int = 1,
        first_round_temperature: float = None,
        exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
        **kwargs
    ):
        """
        Initialize RSA self-evolve.

        Args:
            model_name: Model path
            context_window: Context window size (1=Markovian, -1=all)
            first_round_temperature: Temperature for round 0 (None = use default)
            exec_timeout: SQL execution timeout in seconds
            **kwargs: Additional args passed to base
        """
        super().__init__(model_name, **kwargs)
        self.context_window = context_window
        self.first_round_temperature = first_round_temperature
        self.exec_timeout = exec_timeout

    def build_prompt(
        self,
        problem: Dict,
        iteration: int,
        sampled_candidates: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """
        Build prompt based on iteration.

        Args:
            problem: Problem dict
            iteration: Current iteration (0 = first)
            sampled_candidates: Sampled candidates for aggregation

        Returns:
            Formatted prompt
        """
        question = problem['orig_prompt']
        instruction = problem.get('instruction', '')

        if iteration == 0 or not sampled_candidates:
            # First iteration: elicit prompt
            prompt = build_elicit_prompt(question)
            phase = "elicit"
        else:
            # Subsequent iterations: aggregation prompt
            prompt = aggregate_prompt(question, sampled_candidates)
            phase = "aggregate"

        if instruction:
            prompt += '\n\n' + instruction

        return self.render_prompt(prompt, phase=phase)

    def select_candidates(
        self,
        candidates: List[Any],
        M: int,
        seed: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """
        Select M candidates using uniform random sampling.

        Args:
            candidates: All candidates
            M: Number to select
            seed: Random seed

        Returns:
            Selected candidates
        """
        return self.sample_candidates(candidates, M, seed)

    def process_responses(
        self,
        responses: List[str],
        db_path: Optional[str]
    ) -> List[Dict]:
        """
        Process raw responses: extract SQL, execute in parallel, and create candidate dicts.

        Args:
            responses: List of raw response strings
            db_path: Database path for execution

        Returns:
            List of candidate dicts with sql, raw_response, exec_info
        """
        # Execute in parallel using sql_utils.execute_candidates_parallel (via base class)
        # It handles extract_sql internally and returns exec_info with 'sql' field
        if db_path:
            exec_infos = self.execute_parallel(responses, db_path, timeout=self.exec_timeout)
        else:
            exec_infos = [{'sql': self.extract_sql(resp)} for resp in responses]

        # Build candidates
        candidates = []
        for resp, exec_info in zip(responses, exec_infos):
            candidates.append({
                'sql': exec_info.get('sql', ''),
                'raw_response': resp,
                'exec_info': exec_info,
            })
        return candidates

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
        Run single RSA iteration.

        New logic (K//M prompts):
        - Round 0: Generate K candidates (elicit)
        - Round 1+: Create K//M prompts, each with M uniformly sampled candidates
                    Each prompt generates M outputs, total = K

        All candidates are executed against the database to record exec_info
        for fast evaluation.

        Args:
            problems: List of problems
            K: Total candidates to generate
            M: Candidates to sample for each aggregation prompt
            temperature: Sampling temperature
            max_tokens: Max tokens
            iteration: Current iteration

        Returns:
            Updated problems
        """
        import random
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)

        # Use first_round_temperature for round 0
        round_temp = self.first_round_temperature if (iteration == 0 and self.first_round_temperature) else temperature

        if iteration == 0:
            # Round 0: Simple elicit, generate K candidates
            requests = []
            for problem in problems:
                prompt = self.build_prompt(problem, iteration, sampled_candidates=None)
                requests.append(prompt)

            print("\n=== First prompt example (ELICIT) ===")
            print(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
            print("=" * 50)

            print(f"[vLLM #1] Generating {K} candidates (temp={round_temp})...")
            all_responses = self.generate_candidates(requests, K, round_temp, max_tokens)

            print("\n=== First response example ===")
            print(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            print("=" * 50)

            # Batch execute: collect all (db_path, responses) pairs
            print(f"[CPU] Executing SQL for {len(problems)} problems × {K} candidates...")
            batch_inputs = [(p.get('db_path'), resps) for p, resps in zip(problems, all_responses)]
            batch_results = self.execute_batch(batch_inputs, timeout=self.exec_timeout)

            # Distribute results back to problems
            for problem, responses, exec_infos in zip(problems, all_responses, batch_results):
                candidates = []
                for resp, exec_info in zip(responses, exec_infos):
                    candidates.append({
                        'sql': exec_info.get('sql', ''),
                        'raw_response': resp,
                        'exec_info': exec_info,
                    })

                old_history = problem.get('candidate_history', [])
                new_history = self.manage_history(old_history, candidates, self.context_window)
                problem['candidate_history'] = new_history
                problem['candidates'] = candidates

            # Print execution stats for first problem
            first_cands = problems[0]['candidates']
            valid = sum(1 for c in first_cands if c['exec_info'].get('syntax_valid') and c['exec_info'].get('has_result'))
            print(f"✓ Round {iteration} complete: {valid}/{len(first_cands)} valid for first problem")

        else:
            # Round 1+: K//M prompts, each with M sampled candidates, each generates M outputs
            num_prompts = K // M
            outputs_per_prompt = M

            print(f"\n=== Round {iteration}: {num_prompts} prompts × {outputs_per_prompt} outputs = {K} candidates ===")

            # Build K//M prompts for each problem
            all_requests = []
            request_metadata = []  # Track which problem each request belongs to

            for prob_idx, problem in enumerate(problems):
                candidate_history = problem.get('candidate_history', [])
                all_candidates = self.flatten_history(candidate_history) if candidate_history else []

                if not all_candidates:
                    # No history, use elicit prompt for all
                    for _ in range(num_prompts):
                        prompt = self.build_prompt(problem, iteration, sampled_candidates=None)
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)
                else:
                    # Create K//M prompts with different random samples
                    # Extract SQL strings for prompt (candidates are now dicts)
                    all_sqls = [c['sql'] if isinstance(c, dict) else c for c in all_candidates]

                    for prompt_idx in range(num_prompts):
                        # Uniform sample M candidates (with replacement if needed)
                        if len(all_sqls) >= M:
                            sampled = random.sample(all_sqls, M)
                        else:
                            sampled = random.choices(all_sqls, k=M)

                        prompt = self.build_prompt(problem, iteration, sampled_candidates=sampled)
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)

            # Print first prompt example
            if all_requests:
                print("\n=== First prompt example (AGGREGATION) ===")
                print(all_requests[0][:2000] + "..." if len(all_requests[0]) > 2000 else all_requests[0])
                print("=" * 50)

            # Generate M outputs per prompt
            print(f"[vLLM #2] Generating {len(all_requests)} prompts × {outputs_per_prompt} outputs...")
            from vllm import SamplingParams
            sampling_params = SamplingParams(
                n=outputs_per_prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )
            outputs = self.llm.generate(all_requests, sampling_params)

            # Log vLLM call for debug
            phase = "elicit" if iteration == 0 else "aggregate"
            all_responses = [[o.text for o in out.outputs] for out in outputs]
            self.vllm_logger.log_call(
                phase=phase,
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

            # Batch execute: collect all (db_path, responses) pairs
            print(f"[CPU] Executing SQL for {len(problems)} problems...")
            batch_inputs = [(problems[i].get('db_path'), problem_responses[i]) for i in range(len(problems))]
            batch_results = self.execute_batch(batch_inputs, timeout=self.exec_timeout)

            # Distribute results back to problems
            for prob_idx, problem in enumerate(problems):
                responses = problem_responses[prob_idx]
                exec_infos = batch_results[prob_idx]
                candidates = []
                for resp, exec_info in zip(responses, exec_infos):
                    candidates.append({
                        'sql': exec_info.get('sql', ''),
                        'raw_response': resp,
                        'exec_info': exec_info,
                    })

                old_history = problem.get('candidate_history', [])
                new_history = self.manage_history(old_history, candidates, self.context_window)
                problem['candidate_history'] = new_history
                problem['candidates'] = candidates

            # Print stats
            total_generated = sum(len(r) for r in problem_responses.values())
            first_cands = problems[0]['candidates']
            valid = sum(1 for c in first_cands if c['exec_info'].get('syntax_valid') and c['exec_info'].get('has_result'))
            print(f"✓ Round {iteration} complete: {total_generated} candidates, {valid}/{len(first_cands)} valid for first problem")

        return problems

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print RSA-specific configuration."""
        print(f"\n{'='*60}")
        print(f"RSA (Random Sample Aggregation) Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  K (rollouts per iteration): {K}")
        print(f"  M (samples for aggregation): {M}")
        print(f"  T (total iterations): {T}")
        ctx_desc = 'Markovian' if self.context_window == 1 else 'Multi-step' if self.context_window > 1 else 'Full history'
        print(f"  Context window: {self.context_window} ({ctx_desc})")
        print(f"  Temperature: {temperature}")
        if self.first_round_temperature is not None:
            print(f"  First round temperature: {self.first_round_temperature}")
        print(f"  Exec timeout: {self.exec_timeout}s")
        print(f"  SQL execution: enabled (for fast eval)")
        print(f"{'='*60}\n")
