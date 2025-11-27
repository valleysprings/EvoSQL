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


def aggregate_prompt(question: str, candidate_answers: List[str], task_type: str = "sql") -> str:
    """
    Build aggregation prompt from question and candidate solutions.

    Args:
        question: Original problem statement
        candidate_answers: List of candidate solutions
        task_type: "code" for code generation, "sql" for SQL generation
    """
    parts = []

    if task_type == "sql":
        parts.append(
            "You are a data science expert. Below, you are provided with a database schema and a natural language question. "
            "You are also given several candidate SQL queries that attempt to answer the question. "
            "Some candidates may be incorrect or contain errors. "
            "Carefully analyze each candidate, identify their strengths and weaknesses, and aggregate the useful ideas "
            "to produce a single, high-quality SQL query. "
            "If candidates disagree, reason about which approach is correct based on the database schema and question requirements."
        )
        parts.append("\n" + question.strip() + "\n")
        parts.append("\nCandidate SQL queries (may contain mistakes):\n")
        for i, ans in enumerate(candidate_answers, 1):
            ans_str = (ans or "").strip()
            parts.append(f"---- Candidate {i} ----\n{ans_str}\n")
        parts.append(
            "\nInstructions:\n"
            "- Analyze each candidate carefully\n"
            "- Identify common patterns and differences\n"
            "- Consider which approach best matches the question requirements\n"
            "- Generate an improved SQL query that combines the best ideas\n"
            "- Make sure to follow the output format with ```sql ``` tags\n"
            "\nNow provide an improved and correct SQL query with your reasoning."
        )
    else:
        # Code generation prompt
        parts.append(
            "You are given a python code implementation problem and several candidate code blocks with their reasoning. "
            "Some candidates may be incorrect or contain errors. "
            "Aggregate the useful ideas and produce a single, high-quality solution. "
            "Reason carefully; if candidates disagree, choose the correct path."
        )
        parts.append(question.strip() + "\n")
        parts.append("Candidate solutions (may contain mistakes):\n")
        for i, ans in enumerate(candidate_answers, 1):
            ans_str = (ans or "").strip()
            parts.append(f"---- Solution {i} ----\n{ans_str}\n")
        parts.append(
            "\nNow provide an improved and correct solution along with its reasoning."
        )

    return "\n".join(parts)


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
        task_type: str = "sql",
        **kwargs
    ):
        """
        Initialize RSA self-evolve.

        Args:
            model_name: Model path
            context_window: Context window size (1=Markovian, -1=all)
            task_type: "sql" or "code"
            **kwargs: Additional args passed to base
        """
        super().__init__(model_name, **kwargs)
        self.context_window = context_window
        self.task_type = task_type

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
            prompt = aggregate_prompt(question, sampled_candidates, task_type=self.task_type)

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

        Args:
            problems: List of problems
            K: Candidates to generate
            M: Candidates to sample for aggregation
            temperature: Sampling temperature
            max_tokens: Max tokens
            iteration: Current iteration

        Returns:
            Updated problems
        """
        seed = kwargs.get('seed', self.seed) + iteration
        requests = []

        for problem in problems:
            candidate_history = problem.get('candidate_history', [])

            # Flatten and sample candidates
            all_candidates = self.flatten_history(candidate_history) if candidate_history else None

            if all_candidates and len(all_candidates) > 0:
                sampled = self.select_candidates(all_candidates, M, seed=seed)
            else:
                sampled = None

            # Build prompt
            prompt = self.build_prompt(problem, iteration, sampled)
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

        # Generate K candidates
        print(f"Generating {K} candidates...")
        all_responses = self.generate_candidates(requests, K, temperature, max_tokens)

        if iteration == 0:
            print("\n=== First response example ===")
            print(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            print("=" * 50)

        # Update problems
        for problem, responses in zip(problems, all_responses):
            old_history = problem.get('candidate_history', [])
            new_history = self.manage_history(old_history, responses, self.context_window)
            problem['candidate_history'] = new_history
            problem['candidates'] = responses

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
        print(f"  Task type: {self.task_type}")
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
    task_type: str = "sql",
    resume: bool = False,
    **dataset_kwargs
):
    """
    Run RSA self-evolve loop.

    Backward-compatible wrapper around RSASelfEvolve class.
    """
    evolve = RSASelfEvolve(
        model_name=model_name,
        context_window=context_window,
        task_type=task_type,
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
