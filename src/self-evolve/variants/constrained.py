"""
Skeleton-Constrained Self-Evolve (V3).

Key improvements:
1. Round 0: Elicit with decomposition, extract skeleton from consensus
2. Router: Detect easy vs hard tasks based on consistency
3. Controlled mutation: Each version mutates DIFFERENT parts (not random)
4. Verifier: LLM confidence scoring without gold answer leakage
5. Skeleton constraint: Mutations must preserve skeleton structure

Flow:
- Round 0: Generate K candidates (elicit) -> Extract skeleton from consensus
- Router: Check consistency -> Easy tasks skip mutation
- Round 1+: Generate mutations on fixed skeleton (controlled parts)
          -> Verify with LLM (syntax + confidence)
          -> Select top candidates
"""

# ============================================================
# Configuration Constants (avoid hardcoding in functions)
# ============================================================

# Consistency check thresholds
DEFAULT_VALID_RATIO_THRESHOLD = 0.7      # Min ratio of syntax-valid candidates
DEFAULT_CONSISTENCY_THRESHOLD = 0.6       # Min skeleton/result consistency to skip mutation

# Verifier parameters
DEFAULT_VERIFIER_TEMPERATURE = 0.1        # Low temperature for deterministic verification
DEFAULT_VERIFIER_MAX_TOKENS = 256         # Max tokens for verifier response

# Mutation targets (order matters for controlled mutation)
DEFAULT_MUTATION_TARGETS = ["SELECT", "FROM_JOIN", "WHERE", "GROUP_ORDER"]

# ============================================================

import os
import sys
import random
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
from tqdm import tqdm

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from prompt.evolve_v3 import (
    build_elicit_prompt_v3,
    build_mutation_prompt_v3,
    build_verifier_prompt_v3,
    parse_verifier_response,
    MUTATION_INSTRUCTIONS,
)
from core.base_evolve import BaseSelfEvolve


def extract_skeleton_from_sql(sql: str) -> str:
    """
    Extract structural skeleton from SQL.
    Keeps clause structure, replaces specific values with placeholders.

    Args:
        sql: SQL query string

    Returns:
        Skeleton template
    """
    if not sql:
        return ""

    sql_upper = sql.strip().upper()
    skeleton_parts = []

    # Detect subquery
    has_subquery = 'SELECT' in sql_upper[sql_upper.find('FROM'):] if 'FROM' in sql_upper else False

    # SELECT clause
    if 'SELECT' in sql_upper:
        from_idx = sql_upper.find('FROM') if 'FROM' in sql_upper else len(sql_upper)
        select_part = sql_upper[:from_idx]
        if 'DISTINCT' in select_part:
            skeleton_parts.append("SELECT DISTINCT [COLUMNS]")
        elif any(agg in sql_upper for agg in ['COUNT(', 'SUM(', 'AVG(', 'MAX(', 'MIN(']):
            skeleton_parts.append("SELECT [AGGREGATION]")
        else:
            skeleton_parts.append("SELECT [COLUMNS]")

    # FROM clause
    if 'FROM' in sql_upper:
        skeleton_parts.append("FROM [TABLES]")

    # JOIN clauses
    if 'LEFT JOIN' in sql_upper:
        skeleton_parts.append("LEFT JOIN [TABLE] ON [CONDITION]")
    elif 'RIGHT JOIN' in sql_upper:
        skeleton_parts.append("RIGHT JOIN [TABLE] ON [CONDITION]")
    elif 'INNER JOIN' in sql_upper or 'JOIN' in sql_upper:
        skeleton_parts.append("JOIN [TABLE] ON [CONDITION]")

    # WHERE clause
    if 'WHERE' in sql_upper:
        if has_subquery:
            skeleton_parts.append("WHERE [CONDITIONS WITH SUBQUERY]")
        else:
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


def check_consistency(
    candidates: List[Dict],
    consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
    valid_ratio_threshold: float = DEFAULT_VALID_RATIO_THRESHOLD,
) -> Tuple[bool, str, Dict]:
    """
    Check if candidates are consistent enough to skip mutation.

    Args:
        candidates: List of dicts with 'sql', 'exec_info', 'skeleton'
        consistency_threshold: Min skeleton/result consistency to be considered consistent
        valid_ratio_threshold: Min ratio of syntax-valid candidates

    Returns:
        (is_consistent, majority_skeleton, stats)
    """
    # Only consider valid candidates
    valid_cands = [c for c in candidates if c.get('exec_info', {}).get('syntax_valid', False)]

    if not valid_cands:
        return False, "", {"valid_ratio": 0, "skeleton_consistency": 0, "result_consistency": 0}

    valid_ratio = len(valid_cands) / len(candidates)

    # Check skeleton consistency
    skeletons = [c.get('skeleton', '') for c in valid_cands]
    skeleton_counter = Counter(skeletons)
    majority_skeleton, majority_count = skeleton_counter.most_common(1)[0]
    skeleton_consistency = majority_count / len(valid_cands)

    # Check result consistency
    result_cands = [c for c in valid_cands if c.get('exec_info', {}).get('has_result', False)]
    if result_cands:
        result_hashes = [c.get('exec_info', {}).get('result_hash', 0) for c in result_cands]
        result_counter = Counter(result_hashes)
        _, result_majority_count = result_counter.most_common(1)[0]
        result_consistency = result_majority_count / len(result_cands)
    else:
        result_consistency = 0

    stats = {
        "valid_ratio": valid_ratio,
        "skeleton_consistency": skeleton_consistency,
        "result_consistency": result_consistency,
        "n_valid": len(valid_cands),
        "n_total": len(candidates),
    }

    # Consider consistent if:
    # 1. High valid ratio AND
    # 2. High skeleton consistency OR high result consistency
    is_consistent = (
        valid_ratio >= valid_ratio_threshold and
        (skeleton_consistency >= consistency_threshold or result_consistency >= consistency_threshold)
    )

    return is_consistent, majority_skeleton, stats


class ConstrainedSelfEvolve(BaseSelfEvolve):
    """
    Skeleton-Constrained (V3) implementation.

    Features:
    - Elicit with decomposition
    - Consistency-based routing
    - Controlled mutation targets
    - LLM verifier for confidence scoring
    """

    def __init__(
        self,
        model_name: str,
        # Consistency check parameters
        consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
        valid_ratio_threshold: float = DEFAULT_VALID_RATIO_THRESHOLD,
        skip_mutation_if_consistent: bool = True,
        # Temperature parameters
        first_round_temperature: float = None,  # If set, use lower temp for round 0
        # Forced mutation parameters
        min_mutation_rounds: int = 0,  # Force mutation for first N rounds (0 = disabled)
        # Verifier parameters
        use_verifier: bool = True,
        verifier_temperature: float = DEFAULT_VERIFIER_TEMPERATURE,
        verifier_max_tokens: int = DEFAULT_VERIFIER_MAX_TOKENS,
        # Mutation parameters
        mutation_targets: List[str] = None,
        # Execution parameters
        exec_timeout: float = 30.0,
        **kwargs
    ):
        """
        Initialize V3 self-evolve.

        Args:
            model_name: Model path
            consistency_threshold: Min skeleton/result consistency to skip mutation
            valid_ratio_threshold: Min ratio of syntax-valid candidates
            skip_mutation_if_consistent: Skip mutation for consistent problems
            first_round_temperature: Temperature for round 0 (None = use default)
            min_mutation_rounds: Force mutation for first N rounds regardless of consistency
            use_verifier: Use LLM verifier
            verifier_temperature: Temperature for verifier generation
            verifier_max_tokens: Max tokens for verifier response
            mutation_targets: List of mutation targets in order
            exec_timeout: SQL execution timeout
            **kwargs: Additional args
        """
        super().__init__(model_name, **kwargs)

        # Consistency check
        self.consistency_threshold = consistency_threshold
        self.valid_ratio_threshold = valid_ratio_threshold
        self.skip_mutation_if_consistent = skip_mutation_if_consistent

        # Temperature
        self.first_round_temperature = first_round_temperature

        # Forced mutation
        self.min_mutation_rounds = min_mutation_rounds

        # Verifier
        self.use_verifier = use_verifier
        self.verifier_temperature = verifier_temperature
        self.verifier_max_tokens = verifier_max_tokens

        # Mutation
        self.mutation_targets = mutation_targets or DEFAULT_MUTATION_TARGETS

        # Execution
        self.exec_timeout = exec_timeout

    def get_extra_problem_fields(self, row: Dict) -> Dict:
        """Add V3-specific fields."""
        return {
            'skeleton': '',
            'is_consistent': False,
            'consistency_stats': {},
            'round_0_candidates': [],
            'current_round_candidates': [],
            'selected_candidates': [],
        }

    def build_prompt(
        self,
        problem: Dict,
        iteration: int,
        **kwargs
    ) -> str:
        """Build prompt - delegates to specific builders."""
        question = problem['orig_prompt']

        if iteration == 0:
            prompt = build_elicit_prompt_v3(question)
        else:
            # Mutation prompt
            skeleton = kwargs.get('skeleton', problem.get('skeleton', ''))
            base_sql = kwargs.get('base_sql', '')
            exec_status = kwargs.get('exec_status', '')
            mutation_target = kwargs.get('mutation_target', 'SELECT')

            prompt = build_mutation_prompt_v3(
                question=question,
                skeleton=skeleton,
                base_sql=base_sql,
                exec_status=exec_status,
                mutation_target=mutation_target
            )

        return self.render_prompt(prompt)

    def select_candidates(
        self,
        candidates: List[Dict],
        M: int,
        strategy: str = 'confidence',
        **kwargs
    ) -> List[Dict]:
        """
        Select top M candidates.

        Strategies:
            - 'confidence': Sort by confidence score
            - 'diverse': Mix of high confidence and diverse skeletons
            - 'execution': Prioritize execution success

        Args:
            candidates: Candidates with scores
            M: Number to select
            strategy: Selection strategy

        Returns:
            Selected candidates
        """
        if len(candidates) <= M:
            return candidates

        if strategy == 'confidence':
            sorted_cands = sorted(
                candidates,
                key=lambda x: x.get('confidence', 0),
                reverse=True
            )
            return sorted_cands[:M]

        elif strategy == 'execution':
            def sort_key(c):
                exec_info = c.get('exec_info', {})
                if exec_info.get('has_result'):
                    return (3, c.get('confidence', 0))
                elif exec_info.get('syntax_valid'):
                    return (2, c.get('confidence', 0))
                elif exec_info.get('timeout'):
                    return (1, c.get('confidence', 0))
                else:
                    return (0, c.get('confidence', 0))

            sorted_cands = sorted(candidates, key=sort_key, reverse=True)
            return sorted_cands[:M]

        elif strategy == 'diverse':
            sorted_cands = sorted(
                candidates,
                key=lambda x: x.get('confidence', 0),
                reverse=True
            )

            selected = []
            seen_skeletons = set()

            # First pass: one per skeleton
            for c in sorted_cands:
                skel = c.get('skeleton', '')
                if skel not in seen_skeletons and len(selected) < M:
                    selected.append(c)
                    seen_skeletons.add(skel)

            # Second pass: fill remaining with top confidence
            for c in sorted_cands:
                if c not in selected and len(selected) < M:
                    selected.append(c)

            return selected[:M]

        return candidates[:M]

    def run_round_0(
        self,
        problems: List[Dict],
        K: int,
        temperature: float,
        max_tokens: int,
    ) -> List[Dict]:
        """
        Round 0: Generate initial candidates with elicit prompt.
        Extract skeleton from majority consensus.

        Args:
            problems: List of problems
            K: Candidates to generate
            temperature: Sampling temperature
            max_tokens: Max tokens

        Returns:
            Updated problems
        """
        requests = []
        for problem in problems:
            prompt = self.build_prompt(problem, iteration=0)
            requests.append(prompt)

        # Use first_round_temperature if set, otherwise use default temperature
        round_0_temp = self.first_round_temperature if self.first_round_temperature is not None else temperature

        print(f"\n=== Round 0: Elicit (generating {K} candidates) ===")
        print(f"Temperature: {round_0_temp}" + (f" (first_round_temperature)" if self.first_round_temperature is not None else ""))
        print(f"First prompt example:\n{requests[0][:1500]}...")
        print("=" * 50)

        all_responses = self.generate_candidates(requests, K, round_0_temp, max_tokens)

        # Process results
        for problem, responses in tqdm(zip(problems, all_responses), desc="Processing Round 0", total=len(problems)):
            db_path = problem.get('db_path')

            candidates = []
            for resp in responses:
                sql = self.extract_sql(resp)
                skeleton = extract_skeleton_from_sql(sql)

                exec_info = {}
                if db_path and os.path.exists(db_path):
                    exec_info = self.execute_sql(db_path, sql, self.exec_timeout)

                candidates.append({
                    'sql': sql,
                    'raw_response': resp,
                    'skeleton': skeleton,
                    'exec_info': exec_info,
                })

            # Check consistency and extract majority skeleton
            is_consistent, majority_skeleton, consistency_stats = check_consistency(
                candidates,
                consistency_threshold=self.consistency_threshold,
                valid_ratio_threshold=self.valid_ratio_threshold,
            )

            problem['round_0_candidates'] = candidates
            problem['is_consistent'] = is_consistent
            problem['consistency_stats'] = consistency_stats
            problem['skeleton'] = majority_skeleton if majority_skeleton else extract_skeleton_from_sql(candidates[0]['sql'])
            problem['candidates'] = [c['raw_response'] for c in candidates]
            problem['current_round_candidates'] = candidates

        return problems

    def run_mutation_round(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
    ) -> List[Dict]:
        """
        Mutation round: Generate controlled mutations.

        Each of M selected candidates expands to K/M variants.

        Args:
            problems: List of problems
            K: Total candidates to generate
            M: Number of selected base candidates
            temperature: Sampling temperature
            max_tokens: Max tokens
            iteration: Current iteration

        Returns:
            Updated problems
        """
        variants_per_candidate = K // M
        extra_variants = K % M

        requests = []
        request_metadata = []

        for problem in problems:
            if problem.get('is_consistent', False) and self.skip_mutation_if_consistent:
                continue

            question = problem['orig_prompt']
            skeleton = problem.get('skeleton', '')
            # Fix: use `or` instead of default to handle empty list case
            selected_candidates = problem.get('selected_candidates') or problem.get('round_0_candidates', [])

            if not selected_candidates:
                continue

            variant_idx = 0
            for cand_idx, base_cand in enumerate(selected_candidates[:M]):
                base_sql = base_cand.get('sql', '')
                exec_status = self.get_status_string(base_cand.get('exec_info', {}))

                n_variants = variants_per_candidate + (1 if cand_idx < extra_variants else 0)

                for i in range(n_variants):
                    target = self.mutation_targets[variant_idx % len(self.mutation_targets)]
                    prompt = self.build_prompt(
                        problem, iteration,
                        skeleton=skeleton,
                        base_sql=base_sql,
                        exec_status=exec_status,
                        mutation_target=target
                    )
                    requests.append(prompt)
                    request_metadata.append({
                        'problem_idx': problems.index(problem),
                        'mutation_target': target,
                        'base_cand_idx': cand_idx,
                    })
                    variant_idx += 1

        if not requests:
            print(f"\n=== Round {iteration}: All problems consistent, skipping mutation ===")
            return problems

        print(f"\n=== Round {iteration}: Mutation (generating {len(requests)} variants) ===")
        print(f"First mutation prompt example:\n{requests[0][:1500]}...")
        print("=" * 50)

        # Generate one response per prompt (controlled targets)
        from vllm import SamplingParams
        sampling_params = SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.generate(requests, sampling_params)

        # Group results by problem
        problem_candidates = {i: [] for i in range(len(problems))}

        for output, meta in zip(outputs, request_metadata):
            resp = output.outputs[0].text
            problem_idx = meta['problem_idx']
            problem = problems[problem_idx]

            sql = self.extract_sql(resp)
            skeleton = extract_skeleton_from_sql(sql)
            db_path = problem.get('db_path')

            exec_info = {}
            if db_path and os.path.exists(db_path):
                exec_info = self.execute_sql(db_path, sql, self.exec_timeout)

            problem_candidates[problem_idx].append({
                'sql': sql,
                'raw_response': resp,
                'skeleton': skeleton,
                'exec_info': exec_info,
                'mutation_target': meta['mutation_target'],
            })

        # Run verifier if enabled
        if self.use_verifier:
            print("Running verifier...")
            self._run_verifier(problems, problem_candidates)

        # Update problems
        for problem_idx, cands in problem_candidates.items():
            if not cands:
                continue

            problem = problems[problem_idx]
            problem['current_round_candidates'] = cands

            # Select top M for next iteration
            selected = self.select_candidates(cands, M, strategy='confidence')
            problem['selected_candidates'] = selected

            # Update consistency check
            is_consistent, _, _ = check_consistency(
                cands,
                consistency_threshold=self.consistency_threshold,
                valid_ratio_threshold=self.valid_ratio_threshold,
            )
            problem['is_consistent'] = is_consistent

        return problems

    def _run_verifier(
        self,
        problems: List[Dict],
        problem_candidates: Dict[int, List[Dict]]
    ):
        """Run LLM verifier on candidates."""
        all_verify_requests = []
        verify_metadata = []

        for problem_idx, cands in problem_candidates.items():
            problem = problems[problem_idx]
            question = problem['orig_prompt']

            for cand in cands:
                sql = cand['sql']
                exec_status = self.get_status_string(cand.get('exec_info', {}))
                prompt = build_verifier_prompt_v3(question, sql, exec_status)
                chat_prompt = self.render_prompt(prompt)
                all_verify_requests.append(chat_prompt)
                verify_metadata.append((problem_idx, cand))

        from vllm import SamplingParams
        verify_params = SamplingParams(
            n=1,
            temperature=self.verifier_temperature,
            max_tokens=self.verifier_max_tokens,
        )
        verify_outputs = self.llm.generate(all_verify_requests, verify_params)

        for output, (problem_idx, cand) in zip(verify_outputs, verify_metadata):
            resp = output.outputs[0].text
            scores = parse_verifier_response(resp)
            cand['confidence'] = scores['confidence']
            cand['verifier_scores'] = scores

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
        Run single V3 iteration.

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
        if iteration == 0:
            return self.run_round_0(problems, K, temperature, max_tokens)
        else:
            # Count consistent vs needs-mutation
            n_consistent = sum(1 for p in problems if p.get('is_consistent', False))
            n_needs_mutation = len(problems) - n_consistent
            print(f"  Consistent: {n_consistent}, Needs mutation: {n_needs_mutation}")

            # Check if we should force mutation (min_mutation_rounds)
            force_mutation = iteration <= self.min_mutation_rounds
            if force_mutation:
                print(f"  Forcing mutation (iteration {iteration} <= min_mutation_rounds {self.min_mutation_rounds})")
                # Temporarily mark all problems as non-consistent for this round
                for p in problems:
                    p['_original_consistent'] = p.get('is_consistent', False)
                    p['is_consistent'] = False

            if self.skip_mutation_if_consistent and n_needs_mutation == 0 and not force_mutation:
                print("  All problems consistent, stopping early.")
                return problems

            result = self.run_mutation_round(problems, K, M, temperature, max_tokens, iteration)

            # Restore original consistency status if we forced mutation
            if force_mutation:
                for p in problems:
                    if '_original_consistent' in p:
                        p['is_consistent'] = p.pop('_original_consistent')

            return result

    def get_final_candidates(self, problem: Dict) -> List[Any]:
        """Get final candidates for export."""
        # V3: use current_round_candidates or round_0_candidates
        final = problem.get('current_round_candidates', [])
        if not final:
            final = problem.get('round_0_candidates', [])
        return final

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print V3-specific configuration."""
        print(f"\n{'='*60}")
        print(f"Skeleton-Constrained (V3) Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  K (candidates per iteration): {K}")
        print(f"  M (selected for next): {M}")
        print(f"  T (total iterations): {T}")
        print(f"  Temperature: {temperature}")
        if self.first_round_temperature is not None:
            print(f"  First round temperature: {self.first_round_temperature}")
        print(f"  Use verifier: {self.use_verifier}")
        print(f"  Consistency threshold: {self.consistency_threshold}")
        print(f"  Skip mutation if consistent: {self.skip_mutation_if_consistent}")
        if self.min_mutation_rounds > 0:
            print(f"  Min mutation rounds: {self.min_mutation_rounds}")
        print(f"{'='*60}\n")


# Convenience function for backward compatibility
def skeleton_constrained_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    data_source: str = "spider",
    # Generation parameters
    K: int = 16,
    M: int = 4,
    T: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 2048,
    # Model parameters
    tp_size: int = 1,
    dtype: str = "bfloat16",
    seed: int = 42,
    resume: bool = False,
    # Consistency check parameters
    consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
    valid_ratio_threshold: float = DEFAULT_VALID_RATIO_THRESHOLD,
    skip_mutation_if_consistent: bool = True,
    # Temperature parameters
    first_round_temperature: float = None,
    # Forced mutation parameters
    min_mutation_rounds: int = 0,
    # Verifier parameters
    use_verifier: bool = True,
    verifier_temperature: float = DEFAULT_VERIFIER_TEMPERATURE,
    verifier_max_tokens: int = DEFAULT_VERIFIER_MAX_TOKENS,
    # Mutation parameters
    mutation_targets: List[str] = None,
    # Execution parameters
    exec_timeout: float = 30.0,
    **dataset_kwargs
):
    """
    Run V3 self-evolve loop.

    Backward-compatible wrapper.
    """
    evolve = ConstrainedSelfEvolve(
        model_name=model_name,
        # Consistency check
        consistency_threshold=consistency_threshold,
        valid_ratio_threshold=valid_ratio_threshold,
        skip_mutation_if_consistent=skip_mutation_if_consistent,
        # Temperature
        first_round_temperature=first_round_temperature,
        # Forced mutation
        min_mutation_rounds=min_mutation_rounds,
        # Verifier
        use_verifier=use_verifier,
        verifier_temperature=verifier_temperature,
        verifier_max_tokens=verifier_max_tokens,
        # Mutation
        mutation_targets=mutation_targets,
        # Execution
        exec_timeout=exec_timeout,
        # Model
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
