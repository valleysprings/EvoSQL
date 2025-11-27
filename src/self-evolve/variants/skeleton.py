"""
Skeleton-Based Self-Evolve.

Key improvements over RSA/V2:
- Extract skeleton after round 0 (structural template)
- Mutation focuses on specific SQL parts (WHERE, SELECT, JOIN, etc.)
- LLM confidence scoring for selection (no gold answer leakage)
"""

import os
import sys
import random
from typing import List, Dict, Any, Optional
from tqdm import tqdm

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from prompt.evolve import build_elicit_prompt
from prompt.skeleton_mutation import (
    build_skeleton_extract_prompt,
    build_mutation_prompt,
    build_confidence_prompt,
    get_mutation_targets_for_iteration,
    parse_confidence_score,
)
from core.base_evolve import BaseSelfEvolve


def extract_skeleton_simple(sql: str) -> str:
    """
    Simple skeleton extraction without LLM.
    Extracts structural pattern from SQL.

    Args:
        sql: SQL query string

    Returns:
        Skeleton template string
    """
    if not sql:
        return ""

    sql_upper = sql.strip().upper()
    skeleton_parts = []

    # SELECT
    if 'SELECT' in sql_upper:
        if 'DISTINCT' in sql_upper:
            skeleton_parts.append("SELECT DISTINCT [COLUMNS]")
        else:
            skeleton_parts.append("SELECT [COLUMNS]")

    # FROM
    if 'FROM' in sql_upper:
        skeleton_parts.append("FROM [TABLES]")

    # JOIN
    if 'JOIN' in sql_upper:
        if 'LEFT JOIN' in sql_upper:
            skeleton_parts.append("LEFT JOIN [TABLE] ON [CONDITION]")
        elif 'RIGHT JOIN' in sql_upper:
            skeleton_parts.append("RIGHT JOIN [TABLE] ON [CONDITION]")
        elif 'INNER JOIN' in sql_upper:
            skeleton_parts.append("INNER JOIN [TABLE] ON [CONDITION]")
        else:
            skeleton_parts.append("JOIN [TABLE] ON [CONDITION]")

    # WHERE
    if 'WHERE' in sql_upper:
        skeleton_parts.append("WHERE [CONDITIONS]")

    # GROUP BY
    if 'GROUP BY' in sql_upper:
        skeleton_parts.append("GROUP BY [COLUMNS]")

    # HAVING
    if 'HAVING' in sql_upper:
        skeleton_parts.append("HAVING [CONDITION]")

    # ORDER BY
    if 'ORDER BY' in sql_upper:
        skeleton_parts.append("ORDER BY [COLUMNS]")

    # LIMIT
    if 'LIMIT' in sql_upper:
        skeleton_parts.append("LIMIT [N]")

    return " ".join(skeleton_parts) if skeleton_parts else "SELECT [COLUMNS] FROM [TABLE]"


class SkeletonSelfEvolve(BaseSelfEvolve):
    """
    Skeleton-Based implementation.

    Uses skeleton extraction and targeted mutation:
    - Iter 0: Elicit + extract skeleton from best candidate
    - Iter 1+: Mutation prompts targeting different SQL parts
    - LLM confidence scoring for selection
    """

    def __init__(
        self,
        model_name: str,
        use_llm_skeleton: bool = False,
        use_llm_confidence: bool = True,
        exec_timeout: float = 30.0,
        **kwargs
    ):
        """
        Initialize skeleton-based self-evolve.

        Args:
            model_name: Model path
            use_llm_skeleton: Use LLM for skeleton extraction
            use_llm_confidence: Use LLM for confidence scoring
            exec_timeout: SQL execution timeout
            **kwargs: Additional args
        """
        super().__init__(model_name, **kwargs)
        self.use_llm_skeleton = use_llm_skeleton
        self.use_llm_confidence = use_llm_confidence
        self.exec_timeout = exec_timeout

    def get_extra_problem_fields(self, row: Dict) -> Dict:
        """Add skeleton-specific fields."""
        return {
            'skeleton': '',
            'selected_candidates': [],
        }

    def build_prompt(
        self,
        problem: Dict,
        iteration: int,
        base_candidate: Optional[Dict] = None,
        mutation_target: str = None,
        **kwargs
    ) -> str:
        """
        Build prompt based on iteration.

        Args:
            problem: Problem dict
            iteration: Current iteration
            base_candidate: Base candidate for mutation
            mutation_target: SQL part to mutate

        Returns:
            Formatted prompt
        """
        question = problem['orig_prompt']

        if iteration == 0:
            # First iteration: elicit prompt
            prompt = build_elicit_prompt(question)
        else:
            # Mutation prompt
            skeleton = problem.get('skeleton', '')
            base_sql = base_candidate.get('sql', '') if base_candidate else ''
            prompt = build_mutation_prompt(question, skeleton, base_sql, mutation_target)

        return self.render_prompt(prompt)

    def select_candidates(
        self,
        candidates: List[Dict],
        M: int,
        include_diverse: bool = True,
        **kwargs
    ) -> List[Dict]:
        """
        Select top M candidates by confidence score.

        Args:
            candidates: Candidates with confidence scores
            M: Number to select
            include_diverse: Include one low-confidence for diversity

        Returns:
            Selected candidates
        """
        if len(candidates) <= M:
            return candidates

        # Sort by confidence
        sorted_cands = sorted(candidates, key=lambda x: x.get('confidence', 0), reverse=True)

        if include_diverse and M >= 2:
            # Take top M-1 and 1 from bottom half for diversity
            top = sorted_cands[:M-1]
            bottom_half = sorted_cands[len(sorted_cands)//2:]
            if bottom_half:
                diverse = [random.choice(bottom_half)]
                return top + diverse
            return sorted_cands[:M]

        return sorted_cands[:M]

    def extract_skeleton(self, sql: str) -> str:
        """
        Extract skeleton from SQL.

        Args:
            sql: SQL query

        Returns:
            Skeleton template
        """
        if self.use_llm_skeleton:
            return self._extract_skeleton_llm(sql)
        return extract_skeleton_simple(sql)

    def _extract_skeleton_llm(self, sql: str) -> str:
        """Extract skeleton using LLM."""
        import re
        prompt = build_skeleton_extract_prompt(sql)
        chat_prompt = self.render_prompt(prompt)

        from vllm import SamplingParams
        sampling_params = SamplingParams(n=1, temperature=0.3, max_tokens=512)
        outputs = self.llm.generate([chat_prompt], sampling_params)
        response = outputs[0].outputs[0].text

        # Try to parse skeleton from response
        skeleton_match = re.search(r'skeleton[:\s]*(.*?)(?:\n\n|mutable|$)', response, re.IGNORECASE | re.DOTALL)
        if skeleton_match:
            return skeleton_match.group(1).strip()

        return extract_skeleton_simple(sql)

    def score_with_confidence(
        self,
        problem: Dict,
        candidates: List[Dict]
    ) -> List[Dict]:
        """
        Score candidates using LLM confidence.

        Args:
            problem: Problem dict
            candidates: Candidates with exec info

        Returns:
            Candidates with confidence scores added
        """
        if not self.use_llm_confidence:
            return candidates

        question = problem['orig_prompt']
        prompts = []

        for cand in candidates:
            sql = cand.get('sql', '')
            exec_info = cand.get('exec_info', {})
            exec_status = self.get_status_string(exec_info)

            prompt = build_confidence_prompt(question, sql, exec_status)
            chat_prompt = self.render_prompt(prompt)
            prompts.append(chat_prompt)

        from vllm import SamplingParams
        sampling_params = SamplingParams(n=1, temperature=0.1, max_tokens=256)
        outputs = self.llm.generate(prompts, sampling_params)

        for cand, output in zip(candidates, outputs):
            response = output.outputs[0].text
            scores = parse_confidence_score(response)
            cand['confidence'] = scores.get('confidence', 5)
            cand['confidence_details'] = scores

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
        Run single skeleton-based iteration.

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
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)

        mutation_targets = get_mutation_targets_for_iteration(iteration, T)
        requests = []

        for problem in problems:
            if iteration == 0:
                # Elicit prompt
                prompt = self.build_prompt(problem, iteration)
            else:
                # Mutation prompt
                candidates = problem.get('selected_candidates', [])
                if candidates:
                    base_cand = random.choice(candidates)
                else:
                    base_cand = None

                target = random.choice(mutation_targets)
                prompt = self.build_prompt(problem, iteration, base_cand, target)

            requests.append(prompt)

        # Print first prompt
        if iteration == 0:
            print("\n=== First prompt (ELICIT) ===")
        else:
            print(f"\n=== First prompt (MUTATION target={mutation_targets[0]}) ===")
        print(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
        print("=" * 50)

        # Generate K candidates
        print(f"Generating {K} candidates...")
        all_responses = self.generate_candidates(requests, K, temperature, max_tokens)

        if iteration == 0:
            print("\n=== First response example ===")
            print(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            print("=" * 50)

        # Process each problem
        for problem, responses in zip(problems, all_responses):
            db_path = problem.get('db_path')

            # Extract SQL and execute
            candidates = []
            for resp in responses:
                sql = self.extract_sql(resp)
                exec_info = {}
                if db_path and os.path.exists(db_path):
                    exec_info = self.execute_sql(db_path, sql, self.exec_timeout)

                candidates.append({
                    'sql': sql,
                    'raw_response': resp,
                    'exec_info': exec_info,
                })

            # After iteration 0: extract skeleton
            if iteration == 0:
                valid_cands = [c for c in candidates if c['exec_info'].get('syntax_valid')]
                if valid_cands:
                    best = max(valid_cands, key=lambda x: (
                        x['exec_info'].get('has_result', False),
                        x['exec_info'].get('num_rows', 0)
                    ))
                    skeleton = self.extract_skeleton(best['sql'])
                    problem['skeleton'] = skeleton
                else:
                    problem['skeleton'] = extract_skeleton_simple(candidates[0]['sql']) if candidates else ""

            # Score with LLM confidence
            if self.use_llm_confidence and candidates:
                candidates = self.score_with_confidence(problem, candidates)

            # Select top M for next iteration
            problem['selected_candidates'] = self.select_candidates(candidates, M)

            # Store all candidates
            history = problem.get('candidate_history', [])
            history.append(candidates)
            problem['candidate_history'] = history
            problem['candidates'] = responses

        return problems

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print skeleton-specific configuration."""
        print(f"\n{'='*60}")
        print(f"Skeleton-Based Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  K (candidates per iteration): {K}")
        print(f"  M (selected for next): {M}")
        print(f"  T (total iterations): {T}")
        print(f"  Temperature: {temperature}")
        print(f"  Use LLM skeleton: {self.use_llm_skeleton}")
        print(f"  Use LLM confidence: {self.use_llm_confidence}")
        print(f"{'='*60}\n")


# Convenience function for backward compatibility
def skeleton_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    K: int = 8,
    M: int = 4,
    T: int = 5,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    resume: bool = False,
    use_llm_skeleton: bool = False,
    use_llm_confidence: bool = True,
    exec_timeout: float = 30.0,
    **dataset_kwargs
):
    """
    Run skeleton self-evolve loop.

    Backward-compatible wrapper.
    """
    evolve = SkeletonSelfEvolve(
        model_name=model_name,
        use_llm_skeleton=use_llm_skeleton,
        use_llm_confidence=use_llm_confidence,
        exec_timeout=exec_timeout,
        tp_size=tp_size,
        dtype=dtype,
        seed=seed,
        T=T,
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
