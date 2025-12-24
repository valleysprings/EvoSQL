"""
Execution-Based Self-Evolve (V2).

Key improvements over RSA:
- Distinct prompts: elicit (first round) vs aggregation (subsequent rounds)
- SQL execution-based confidence: syntax check + has_result
- Selection based on execution results (not random)
"""

import os
import sys
from typing import List, Dict, Any, Optional
from tqdm import tqdm

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from prompt import build_elicit_prompt
from prompt.v2_exec import build_aggregation_prompt
from self_evolve.base.base_evolve import BaseSelfEvolve


class ExecutionBasedSelfEvolve(BaseSelfEvolve):
    """
    Execution-Based (V2) implementation.

    Uses SQL execution results for candidate selection:
    - Iter 0: Elicit prompt (generate from scratch)
    - Iter 1+: Execute candidates -> select top M by exec results -> aggregation prompt
    """

    def __init__(
        self,
        model_name: str,
        context_window: int = 1,
        selection_strategy: str = 'best_first',
        exec_timeout: float = 30.0,
        first_round_temperature: float = None,
        **kwargs
    ):
        """
        Initialize execution-based self-evolve.

        Args:
            model_name: Model path
            context_window: Context window size
            selection_strategy: 'best_first' or 'diverse'
            exec_timeout: SQL execution timeout
            first_round_temperature: Temperature for round 0 (None = use default)
            **kwargs: Additional args
        """
        super().__init__(model_name, **kwargs)
        self.context_window = context_window
        self.selection_strategy = selection_strategy
        self.exec_timeout = exec_timeout
        self.first_round_temperature = first_round_temperature

    def build_prompt(
        self,
        problem: Dict,
        iteration: int,
        selected_candidates: Optional[List[Dict]] = None,
        **kwargs
    ) -> str:
        """
        Build prompt based on iteration.

        Args:
            problem: Problem dict
            iteration: Current iteration (0 = elicit, 1+ = aggregation)
            selected_candidates: Selected candidates with exec info

        Returns:
            Formatted prompt
        """
        question = problem['orig_prompt']

        if iteration == 0 or not selected_candidates:
            # First iteration: elicit prompt
            prompt = build_elicit_prompt(question)
            phase = "elicit"
        else:
            # Subsequent iterations: aggregation prompt with exec info
            prompt = build_aggregation_prompt(question, selected_candidates)
            phase = "aggregate"

        return self.render_prompt(prompt, phase=phase)

    def select_candidates(
        self,
        candidates_with_exec: List[Dict],
        M: int,
        strategy: str = None,
        **kwargs
    ) -> List[Dict]:
        """
        Select top M candidates based on execution results.

        Strategies:
            - 'best_first': Sort by (has_result, syntax_valid, num_rows), take top M
            - 'diverse': Take mix of successful and failed for diversity

        Args:
            candidates_with_exec: Candidates with exec info
            M: Number to select
            strategy: Selection strategy (defaults to self.selection_strategy)

        Returns:
            Selected candidates
        """
        strategy = strategy or self.selection_strategy

        if len(candidates_with_exec) <= M:
            return candidates_with_exec

        if strategy == 'best_first':
            def sort_key(c):
                if c.get('has_result'):
                    return (3, c.get('num_rows', 0))
                elif c.get('syntax_valid'):
                    return (2, 0)
                elif c.get('timeout'):
                    return (1, 0)
                else:
                    return (0, 0)

            sorted_cands = sorted(candidates_with_exec, key=sort_key, reverse=True)
            return sorted_cands[:M]

        elif strategy == 'diverse':
            import random
            successful = [c for c in candidates_with_exec if c.get('has_result')]
            valid_empty = [c for c in candidates_with_exec if c.get('syntax_valid') and not c.get('has_result')]
            failed = [c for c in candidates_with_exec if not c.get('syntax_valid')]

            selected = []
            n_successful = min(len(successful), M - 1) if failed else min(len(successful), M)
            selected.extend(successful[:n_successful])

            remaining = M - len(selected)
            if remaining > 0:
                selected.extend(valid_empty[:remaining])
                remaining = M - len(selected)
            if remaining > 0:
                selected.extend(failed[:remaining])

            return selected[:M]

        else:
            import random
            return random.sample(candidates_with_exec, M)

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
        Run single execution-based iteration.

        New logic (K//M prompts):
        - Round 0: Generate K candidates (elicit)
        - Round 1+: Execute candidates, then create K//M prompts
                    Each prompt samples M candidates from execution-successful pool
                    Each prompt generates M outputs, total = K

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
                prompt = self.build_prompt(problem, iteration, selected_candidates=None)
                requests.append(prompt)

            print("\n=== First prompt example (ELICIT) ===")
            print(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
            print("=" * 50)

            print(f"Generating {K} candidates (temp={round_temp})...")
            all_responses = self.generate_candidates(requests, K, round_temp, max_tokens)

            print("\n=== First response example ===")
            print(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            print("=" * 50)

            # Update problems with new candidates
            for problem, responses in zip(problems, all_responses):
                new_candidates = [{'sql': resp, 'raw_response': resp} for resp in responses]
                old_history = problem.get('candidate_history', [])
                new_history = self.manage_history(old_history, new_candidates, self.context_window)
                problem['candidate_history'] = new_history
                problem['candidates'] = responses

            # Execute all candidates and attach exec_info for fast eval
            self._execute_and_attach_exec_info(problems)

        else:
            # Round 1+: Execute, then K//M prompts, each samples M from successful pool
            num_prompts = K // M
            outputs_per_prompt = M

            print(f"\n=== Round {iteration}: {num_prompts} prompts × {outputs_per_prompt} outputs = {K} candidates ===")

            # Step 1: Batch execute all candidates and get exec info
            print(f"Executing candidates from previous iteration...")

            # Collect batch inputs
            batch_inputs = []
            batch_metadata = []  # [(prob_idx, all_candidates), ...]

            for prob_idx, problem in enumerate(problems):
                candidate_history = problem.get('candidate_history', [])
                if not candidate_history:
                    problem['candidates_with_exec'] = []
                    continue

                all_candidates = self.flatten_history(candidate_history)
                db_path = problem.get('db_path')

                if db_path and os.path.exists(db_path):
                    raw_candidates = [
                        c.get('sql', c) if isinstance(c, dict) else c
                        for c in all_candidates
                    ]
                    batch_inputs.append((db_path, raw_candidates))
                    batch_metadata.append((prob_idx, all_candidates))
                else:
                    # No db_path, wrap candidates with dummy exec info
                    problem['candidates_with_exec'] = [
                        {'sql': c.get('sql', c) if isinstance(c, dict) else c,
                         'raw_response': c.get('raw_response', c) if isinstance(c, dict) else c,
                         'syntax_valid': True, 'has_result': True, 'num_rows': -1}
                        for c in all_candidates
                    ]

            # Batch execute
            if batch_inputs:
                batch_results = self.execute_batch(batch_inputs, timeout=self.exec_timeout)

                # Distribute results back
                for (prob_idx, all_candidates), exec_results in zip(batch_metadata, batch_results):
                    candidates_with_exec = []
                    for cand, exec_info in zip(all_candidates, exec_results):
                        if isinstance(cand, dict):
                            merged = {**cand, **exec_info}
                        else:
                            merged = {'sql': cand, 'raw_response': cand, **exec_info}
                        candidates_with_exec.append(merged)
                    problems[prob_idx]['candidates_with_exec'] = candidates_with_exec

            # Step 2: Build K//M prompts for each problem
            all_requests = []
            request_metadata = []

            for prob_idx, problem in enumerate(problems):
                candidates_with_exec = problem.get('candidates_with_exec', [])

                if not candidates_with_exec:
                    # No candidates, use elicit prompt
                    for _ in range(num_prompts):
                        prompt = self.build_prompt(problem, iteration, selected_candidates=None)
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)
                else:
                    # Sort by execution success for sampling priority
                    # Priority: has_result > syntax_valid > timeout > error
                    def sort_key(c):
                        if c.get('has_result'):
                            return (3, c.get('num_rows', 0))
                        elif c.get('syntax_valid'):
                            return (2, 0)
                        elif c.get('timeout'):
                            return (1, 0)
                        else:
                            return (0, 0)

                    sorted_cands = sorted(candidates_with_exec, key=sort_key, reverse=True)

                    # Create K//M prompts with different samples
                    for prompt_idx in range(num_prompts):
                        # Sample M candidates, preferring successful ones
                        if len(sorted_cands) >= M:
                            # Weighted sampling: top candidates have higher probability
                            # Use top 2*M as pool, then random sample M
                            pool_size = min(len(sorted_cands), 2 * M)
                            pool = sorted_cands[:pool_size]
                            sampled = random.sample(pool, M)
                        else:
                            sampled = random.choices(sorted_cands, k=M)

                        prompt = self.build_prompt(problem, iteration, selected_candidates=sampled)
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)

            # Print first prompt example
            if all_requests:
                print("\n=== First prompt example (AGGREGATION) ===")
                print(all_requests[0])
                print("=" * 50)

            # Step 3: Generate M outputs per prompt
            print(f"Generating {len(all_requests)} prompts × {outputs_per_prompt} outputs...")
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

            # Update problems
            for prob_idx, problem in enumerate(problems):
                responses = problem_responses[prob_idx]
                new_candidates = [{'sql': resp, 'raw_response': resp} for resp in responses]

                old_history = problem.get('candidate_history', [])
                new_history = self.manage_history(old_history, new_candidates, self.context_window)
                problem['candidate_history'] = new_history
                problem['candidates'] = responses

            print(f"✓ Generated {sum(len(r) for r in problem_responses.values())} total candidates")

            # Execute all candidates and attach exec_info for fast eval
            self._execute_and_attach_exec_info(problems)

        return problems

    def _execute_and_attach_exec_info(self, problems: List[Dict]):
        """
        Execute all candidates in candidate_history and attach exec_info.
        This enables fast evaluation without re-executing SQL.
        Uses batch execution for efficiency.
        """
        print(f"[CPU] Executing candidates to attach exec_info...")

        # Collect all (db_path, sqls) pairs and track which candidates need results
        batch_inputs = []
        problem_exec_info = []  # [(prob_idx, needs_exec_list), ...]

        for prob_idx, problem in enumerate(problems):
            candidate_history = problem.get('candidate_history', [])
            if not candidate_history:
                continue

            db_path = problem.get('db_path')
            if not db_path or not os.path.exists(db_path):
                # No db_path, add dummy exec_info
                for round_cands in candidate_history:
                    for cand in round_cands:
                        if isinstance(cand, dict) and 'exec_info' not in cand:
                            cand['exec_info'] = {
                                'syntax_valid': True,
                                'has_result': True,
                                'num_rows': -1
                            }
                continue

            # Collect candidates that need exec_info
            all_candidates = self.flatten_history(candidate_history)
            needs_exec = []

            for cand in all_candidates:
                if isinstance(cand, dict) and 'exec_info' not in cand:
                    needs_exec.append(cand)

            if not needs_exec:
                continue

            # Extract SQL strings
            raw_sqls = []
            for cand in needs_exec:
                sql_text = cand.get('sql', cand.get('raw_response', ''))
                extracted = self.extract_sql(sql_text)
                raw_sqls.append(extracted)

            batch_inputs.append((db_path, raw_sqls))
            problem_exec_info.append((prob_idx, needs_exec))

        if not batch_inputs:
            return

        # Batch execute all at once using base class method
        batch_results = self.execute_batch(batch_inputs, timeout=self.exec_timeout)

        # Attach exec_info back to candidates
        for (prob_idx, needs_exec), exec_results in zip(problem_exec_info, batch_results):
            for cand, exec_info in zip(needs_exec, exec_results):
                cand['exec_info'] = exec_info

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print V2-specific configuration."""
        print(f"\n{'='*60}")
        print(f"Execution-Based (V2) Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  K (rollouts per iteration): {K}")
        print(f"  M (samples for aggregation): {M}")
        print(f"  T (total iterations): {T}")
        print(f"  Context window: {self.context_window}")
        print(f"  Temperature: {temperature}")
        if self.first_round_temperature is not None:
            print(f"  First round temperature: {self.first_round_temperature}")
        print(f"  Selection strategy: {self.selection_strategy}")
        print(f"  Exec timeout: {self.exec_timeout}s")
        print(f"{'='*60}\n")
