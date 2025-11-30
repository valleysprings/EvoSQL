"""
RSA (Random Sample Aggregation) Self-Evolve.

This is the baseline implementation:
- First iteration: elicit prompt (generate from scratch)
- Subsequent iterations: aggregation prompt with sampled candidates
- Random uniform sampling for candidate selection
"""

import os
import sys
from typing import List, Dict, Any, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.base_evolve import BaseSelfEvolve

# Import prompt from centralized prompt module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
from prompt.v1_rsa import build_rsa_aggregate_prompt as aggregate_prompt


class RSASelfEvolve(BaseSelfEvolve):
    """
    RSA (Random Sample Aggregation) implementation.

    Simple baseline that uses:
    - Elicit prompt for first iteration
    - Aggregation prompt with randomly sampled candidates for subsequent iterations
    """

    def __init__(
        self,
        model_name: str,
        context_window: int = 1,
        **kwargs
    ):
        """
        Initialize RSA self-evolve.

        Args:
            model_name: Model path
            context_window: Context window size (1=Markovian, -1=all)
            **kwargs: Additional args passed to base
        """
        super().__init__(model_name, **kwargs)
        self.context_window = context_window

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
            # First iteration: just the question
            prompt = question
        else:
            # Subsequent iterations: aggregation prompt
            prompt = aggregate_prompt(question, sampled_candidates)

        if instruction:
            prompt += '\n\n' + instruction

        return self.render_prompt(prompt)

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

        if iteration == 0:
            # Round 0: Simple elicit, generate K candidates
            requests = []
            for problem in problems:
                prompt = self.build_prompt(problem, iteration, sampled_candidates=None)
                requests.append(prompt)

            print("\n=== First prompt example (ELICIT) ===")
            print(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
            print("=" * 50)

            print(f"Generating {K} candidates...")
            all_responses = self.generate_candidates(requests, K, temperature, max_tokens)

            print("\n=== First response example ===")
            print(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            print("=" * 50)

            # Update problems
            for problem, responses in zip(problems, all_responses):
                old_history = problem.get('candidate_history', [])
                new_history = self.manage_history(old_history, responses, self.context_window)
                problem['candidate_history'] = new_history
                problem['candidates'] = responses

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
                    for prompt_idx in range(num_prompts):
                        # Uniform sample M candidates (with replacement if needed)
                        if len(all_candidates) >= M:
                            sampled = random.sample(all_candidates, M)
                        else:
                            sampled = random.choices(all_candidates, k=M)

                        prompt = self.build_prompt(problem, iteration, sampled_candidates=sampled)
                        all_requests.append(prompt)
                        request_metadata.append(prob_idx)

            # Print first prompt example
            if all_requests:
                print("\n=== First prompt example (AGGREGATION) ===")
                print(all_requests[0][:2000] + "..." if len(all_requests[0]) > 2000 else all_requests[0])
                print("=" * 50)

            # Generate M outputs per prompt
            print(f"Generating {len(all_requests)} prompts × {outputs_per_prompt} outputs...")
            from vllm import SamplingParams
            sampling_params = SamplingParams(
                n=outputs_per_prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )
            outputs = self.llm.generate(all_requests, sampling_params)

            # Group outputs by problem
            problem_responses = {i: [] for i in range(len(problems))}
            for output, prob_idx in zip(outputs, request_metadata):
                for out in output.outputs:
                    problem_responses[prob_idx].append(out.text)

            # Update problems
            for prob_idx, problem in enumerate(problems):
                responses = problem_responses[prob_idx]
                old_history = problem.get('candidate_history', [])
                new_history = self.manage_history(old_history, responses, self.context_window)
                problem['candidate_history'] = new_history
                problem['candidates'] = responses

            print(f"✓ Generated {sum(len(r) for r in problem_responses.values())} total candidates")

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
        print(f"{'='*60}\n")


# Convenience function for backward compatibility
def self_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    K: int = 8,
    M: int = 4,
    T: int = 5,
    context_window: int = 1,
    temperature: float = 1.0,
    max_tokens: int = 8192,
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    resume: bool = False,
    data_source: str = "spider-dev",
    **dataset_kwargs
):
    """
    Run RSA self-evolve loop.

    Backward-compatible wrapper around RSASelfEvolve class.
    """
    evolve = RSASelfEvolve(
        model_name=model_name,
        context_window=context_window,
        tp_size=tp_size,
        dtype=dtype,
        seed=seed,
    )

    return evolve.evolve_loop(
        dataset_loader=dataset_loader,
        output_dir=output_dir,
        data_source=data_source,
        K=K,
        M=M,
        T=T,
        temperature=temperature,
        max_tokens=max_tokens,
        resume=resume,
        **dataset_kwargs
    )
