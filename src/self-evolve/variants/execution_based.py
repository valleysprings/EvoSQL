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

from prompt.evolve import build_elicit_prompt, build_aggregation_prompt
from core.base_evolve import BaseSelfEvolve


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
        **kwargs
    ):
        """
        Initialize execution-based self-evolve.

        Args:
            model_name: Model path
            context_window: Context window size
            selection_strategy: 'best_first' or 'diverse'
            exec_timeout: SQL execution timeout
            **kwargs: Additional args
        """
        super().__init__(model_name, **kwargs)
        self.context_window = context_window
        self.selection_strategy = selection_strategy
        self.exec_timeout = exec_timeout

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
        else:
            # Subsequent iterations: aggregation prompt with exec info
            prompt = build_aggregation_prompt(question, selected_candidates)

        return self.render_prompt(prompt)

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

        Flow:
        1. If iter > 0: Execute previous candidates, get exec info
        2. Select top M candidates based on exec results
        3. Build prompts (elicit for iter 0, aggregation for iter 1+)
        4. Generate K new candidates

        Args:
            problems: List of problems
            K: Candidates to generate
            M: Candidates to select
            temperature: Sampling temperature
            max_tokens: Max tokens
            iteration: Current iteration

        Returns:
            Updated problems
        """
        seed = kwargs.get('seed', self.seed) + iteration
        requests = []

        # Step 1 & 2: Execute and select (for iter > 0)
        if iteration > 0:
            print(f"Executing candidates from previous iteration...")
            for problem in tqdm(problems, desc="Executing SQL"):
                candidate_history = problem.get('candidate_history', [])
                if not candidate_history:
                    problem['selected_candidates'] = None
                    continue

                # Get all candidates from history
                all_candidates = self.flatten_history(candidate_history)

                # Execute each candidate
                db_path = problem.get('db_path')

                if db_path and os.path.exists(db_path):
                    # Get raw SQL strings
                    raw_candidates = [
                        c.get('sql', c) if isinstance(c, dict) else c
                        for c in all_candidates
                    ]
                    exec_results = self.execute_parallel(
                        raw_candidates, db_path,
                        timeout=self.exec_timeout
                    )

                    # Merge exec info
                    candidates_with_exec = []
                    for cand, exec_info in zip(all_candidates, exec_results):
                        if isinstance(cand, dict):
                            merged = {**cand, **exec_info}
                        else:
                            merged = {'sql': cand, 'raw_response': cand, **exec_info}
                        candidates_with_exec.append(merged)

                    # Select top M
                    selected = self.select_candidates(candidates_with_exec, M)
                    problem['selected_candidates'] = selected
                else:
                    # No db_path, fall back to random selection
                    import random
                    random.seed(seed)
                    if len(all_candidates) > M:
                        selected = random.sample(all_candidates, M)
                    else:
                        selected = all_candidates
                    # Wrap in exec info format
                    problem['selected_candidates'] = [
                        {'sql': c.get('sql', c) if isinstance(c, dict) else c,
                         'syntax_valid': True, 'has_result': True, 'num_rows': -1}
                        for c in selected
                    ]

        # Step 3: Build prompts
        for problem in problems:
            selected = problem.get('selected_candidates')
            prompt = self.build_prompt(problem, iteration, selected)
            requests.append(prompt)

        # Print first prompt example
        if iteration == 0:
            print("\n=== First prompt example (ELICIT) ===")
            print(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
            print("=" * 50)
        elif iteration == 1:
            print("\n=== First prompt example (AGGREGATION) ===")
            print(requests[0][:3000] + "..." if len(requests[0]) > 3000 else requests[0])
            print("=" * 50)

        # Step 4: Generate K new candidates
        print(f"Generating {K} candidates...")
        all_responses = self.generate_candidates(requests, K, temperature, max_tokens)

        if iteration == 0:
            print("\n=== First response example ===")
            print(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            print("=" * 50)

        # Update problems with new candidates
        for problem, responses in zip(problems, all_responses):
            # Store as dicts with sql field
            new_candidates = [{'sql': resp, 'raw_response': resp} for resp in responses]

            old_history = problem.get('candidate_history', [])
            new_history = self.manage_history(old_history, new_candidates, self.context_window)
            problem['candidate_history'] = new_history
            problem['candidates'] = responses

        return problems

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
        print(f"  Selection strategy: {self.selection_strategy}")
        print(f"  Exec timeout: {self.exec_timeout}s")
        print(f"{'='*60}\n")


# Convenience function for backward compatibility
def self_evolve_loop_v2(
    model_name: str,
    dataset_loader,
    output_dir: str,
    K: int = 8,
    M: int = 4,
    T: int = 5,
    context_window: int = 1,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    resume: bool = False,
    selection_strategy: str = 'best_first',
    exec_timeout: float = 30.0,
    **dataset_kwargs
):
    """
    Run V2 self-evolve loop.

    Backward-compatible wrapper.
    """
    evolve = ExecutionBasedSelfEvolve(
        model_name=model_name,
        context_window=context_window,
        selection_strategy=selection_strategy,
        exec_timeout=exec_timeout,
        tp_size=tp_size,
        dtype=dtype,
        seed=seed,
    )

    return evolve.evolve_loop(
        dataset_loader=dataset_loader,
        output_dir=output_dir,
        K=K,
        M=M,
        T=T,
        temperature=temperature,
        max_tokens=max_tokens,
        resume=resume,
        **dataset_kwargs
    )


# Alias for compatibility
self_evolve_loop = self_evolve_loop_v2
