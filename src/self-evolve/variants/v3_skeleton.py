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

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from prompt.v2_execution import build_elicit_prompt
from prompt.v3_skeleton import (
    build_skeleton_extract_prompt,
    build_mutation_prompt,
    build_verifier_prompt,
    build_target_selection_prompt,
    parse_target_selection,
    parse_verifier_score,
    MUTATION_TARGETS,
    MUTATION_INSTRUCTIONS,
)
from core.base_evolve import BaseSelfEvolve
from base.candidate_pool import CandidatePool
from utils.skeleton_utils import (
    extract_skeleton,
    extract_skeleton_simple,
    check_consistency,
    run_verifier_batch,
    DEFAULT_SKELETON_TEMPERATURE,
    DEFAULT_SKELETON_MAX_TOKENS,
    DEFAULT_VERIFIER_TEMPERATURE,
    DEFAULT_VERIFIER_MAX_TOKENS,
    DEFAULT_EXEC_TIMEOUT,
    DEFAULT_VALID_RATIO_THRESHOLD,
    DEFAULT_CONSISTENCY_THRESHOLD,
)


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
        # Skeleton extraction
        use_llm_skeleton: bool = False,
        # Verifier
        use_verifier: bool = True,
        verifier_temperature: float = DEFAULT_VERIFIER_TEMPERATURE,
        verifier_max_tokens: int = DEFAULT_VERIFIER_MAX_TOKENS,
        # Temperature control
        first_round_temperature: float = None,  # If set, use different temp for round 0
        # Consistency check
        consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
        valid_ratio_threshold: float = DEFAULT_VALID_RATIO_THRESHOLD,
        skip_mutation_if_consistent: bool = True,
        # Execution
        exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
        # Result-oriented mutation strategy (NEW)
        only_mutate_valid: bool = True,  # Only mutate candidates with valid results
        force_mutation: bool = False,  # Force mutation even if LLM selects NONE
        # Over-sampling strategy (NEW)
        rollout_multiplier: int = 1,  # Generate rollout_multiplier * K candidates, filter to K valid ones
        **kwargs
    ):
        """
        Initialize skeleton-based self-evolve.

        Args:
            model_name: Model path
            use_llm_skeleton: Use LLM for skeleton extraction
            use_verifier: Use LLM verifier for confidence scoring
            verifier_temperature: Temperature for verifier generation
            verifier_max_tokens: Max tokens for verifier response
            first_round_temperature: Temperature for round 0 (None = use default)
            consistency_threshold: Min skeleton/result consistency to skip mutation
            valid_ratio_threshold: Min ratio of syntax-valid candidates
            skip_mutation_if_consistent: Skip mutation for consistent problems
            exec_timeout: SQL execution timeout
            only_mutate_valid: Only select candidates with syntax_valid AND has_result for mutation
            force_mutation: Force mutation even when LLM selects NONE (use GENERAL target)
            rollout_multiplier: Generate N*K candidates per round, keep top-K valid (default 1 = no over-sampling)
            **kwargs: Additional args
        """
        super().__init__(model_name, **kwargs)
        self.use_llm_skeleton = use_llm_skeleton
        self.use_verifier = use_verifier
        self.verifier_temperature = verifier_temperature
        self.verifier_max_tokens = verifier_max_tokens
        self.first_round_temperature = first_round_temperature
        self.consistency_threshold = consistency_threshold
        self.valid_ratio_threshold = valid_ratio_threshold
        self.skip_mutation_if_consistent = skip_mutation_if_consistent
        self.exec_timeout = exec_timeout
        self.only_mutate_valid = only_mutate_valid
        self.force_mutation = force_mutation
        self.rollout_multiplier = rollout_multiplier

    def get_extra_problem_fields(self, row: Dict) -> Dict:
        """Add skeleton-specific fields."""
        return {
            'skeleton': '',
            'is_consistent': False,
            'consistency_stats': {},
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
        **kwargs
    ) -> List[Dict]:
        """
        Select top M candidates by confidence score.

        Args:
            candidates: Candidates with confidence scores
            M: Number to select

        Returns:
            Selected candidates (top M by confidence)
        """
        if len(candidates) <= M:
            return candidates

        # Sort by confidence, select top M
        sorted_cands = sorted(candidates, key=lambda x: x.get('confidence', 0), reverse=True)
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

    def _extract_skeletons_batch(self, sqls: List[str]) -> List[str]:
        """
        Batch extract skeletons using LLM.

        Args:
            sqls: List of SQL queries

        Returns:
            List of skeleton templates
        """
        import re

        if not sqls:
            return []

        # Build all prompts
        prompts = []
        for sql in sqls:
            prompt = build_skeleton_extract_prompt(sql)
            chat_prompt = self.render_prompt(prompt)
            prompts.append(chat_prompt)

        # Single batch LLM call (use config values)
        print(f"Extracting {len(prompts)} skeletons with LLM...")
        from vllm import SamplingParams
        sampling_params = SamplingParams(
            n=1,
            temperature=DEFAULT_SKELETON_TEMPERATURE,
            max_tokens=DEFAULT_SKELETON_MAX_TOKENS
        )
        outputs = self.llm.generate(prompts, sampling_params)

        # Parse results
        skeletons = []
        for output, sql in zip(outputs, sqls):
            response = output.outputs[0].text
            skeleton_match = re.search(r'skeleton[:\s]*(.*?)(?:\n\n|mutable|$)', response, re.IGNORECASE | re.DOTALL)
            if skeleton_match:
                skeletons.append(skeleton_match.group(1).strip())
            else:
                skeletons.append(extract_skeleton_simple(sql))

        return skeletons

    def _run_verifier(
        self,
        problems: List[Dict],
        all_candidates: List[List[Dict]]
    ) -> List[List[Dict]]:
        """
        Run LLM verifier on all candidates.

        Args:
            problems: List of problem dicts
            all_candidates: List of candidate lists (one per problem)

        Returns:
            Updated candidate lists with confidence scores added
        """
        return run_verifier_batch(
            llm=self.llm,
            problems=problems,
            all_candidates=all_candidates,
            render_prompt_fn=self.render_prompt,
            get_status_string_fn=self.get_status_string,
            build_verifier_prompt_fn=build_verifier_prompt,
            parse_verifier_score_fn=parse_verifier_score,
            verifier_temperature=self.verifier_temperature,
            verifier_max_tokens=self.verifier_max_tokens,
        )

    def _finalize_top_k(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        iteration: int
    ):
        """
        Step 4: Select top-K from ALL history for final output.
        Called on last iteration.
        """
        print(f"\n=== Final Round (iteration {iteration}) - Selecting top-K from all history ===")

        for prob_idx, problem in enumerate(problems):
            all_history = []
            for round_cands in problem.get('candidate_history', []):
                all_history.extend(round_cands)

            if all_history:
                # Sort by confidence and select top-K
                sorted_all = sorted(
                    all_history,
                    key=lambda x: x.get('confidence', 0),
                    reverse=True
                )
                problem['top_k_candidates'] = sorted_all[:K]
                problem['selected_candidates'] = self.select_candidates(sorted_all, M)

                # Log scoring summary for this problem
                top_k = sorted_all[:K]
                print(f"\n[Problem {prob_idx}] Top-{K} candidates by confidence:")
                for rank, cand in enumerate(top_k, 1):
                    conf = cand.get('confidence', 0)
                    scores = cand.get('verifier_scores', {})
                    syntax = scores.get('syntax', '-')
                    schema = scores.get('schema', '-')
                    logic = scores.get('logic', '-')
                    completeness = scores.get('completeness', '-')
                    sql_preview = cand.get('sql', '')[:80].replace('\n', ' ')
                    target = cand.get('mutation_target', 'elicit')
                    print(f"  #{rank}: conf={conf}, syntax={syntax}, schema={schema}, "
                          f"logic={logic}, comp={completeness}, target={target}")
                    print(f"       SQL: {sql_preview}...")

        print(f"\n{'='*60}")
        print(f"Final Summary: {len(problems)} problems, each with top-{K} candidates")
        print(f"{'='*60}")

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
        Run single skeleton-based iteration using V3Core.

        VLLM calls:
        - Round 0: generate + [over-gen] + verifier = 2-3 calls
        - Round 1+: target_select + generate + [over-gen] + verifier = 3-4 calls
        """
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)

        # Use first_round_temperature for round 0
        round_temp = self.first_round_temperature if (iteration == 0 and self.first_round_temperature) else temperature

        # Initialize pools if not present
        for problem in problems:
            if 'pool' not in problem:
                problem['pool'] = CandidatePool()

        if iteration == 0:
            # ===== Round 0: Initial generation =====
            # Operations: [vLLM #1] Generate → [CPU] Execute → [vLLM #2?] Over-gen → [CPU] Execute → [vLLM #3] Verify
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}/{T-1}")
            print(f"{'='*60}")
            print(f"\n=== Round 0: Elicit (temp={round_temp}) ===")
            print(f"Operations: Generate → Execute → [Over-gen?] → LLM-Verify")
            prompts = [self.build_prompt(p, 0) for p in problems]

            # Step 1: Generate K candidates
            print(f"\n[vLLM #1] Generate: Elicit {K} candidates per problem...")
            responses = self.generate_candidates(prompts, K, round_temp, max_tokens)

            # Step 2: Execute and add to pool
            print(f"[CPU] Execute: Running SQL and adding to pool...")
            n_added = self._execute_and_add_to_pool(problems, responses)
            print(f"         Added {n_added} candidates to pools")

            # Step 3: Over-gen if needed (per-problem)
            if self.rollout_multiplier > 1:
                # Find problems that need over-gen
                overgen_indices = [i for i, p in enumerate(problems) if p['pool'].valid_size <= K // 2]
                if overgen_indices:
                    extra_K = (self.rollout_multiplier - 1) * K
                    overgen_prompts = [prompts[i] for i in overgen_indices]
                    overgen_problems = [problems[i] for i in overgen_indices]
                    print(f"\n[vLLM #2] Over-gen: {len(overgen_indices)} problems with valid_size <= {K//2}")
                    print(f"         Generating {extra_K} more candidates each...")
                    extra_responses = self.generate_candidates(overgen_prompts, extra_K, round_temp, max_tokens)
                    print(f"[CPU] Execute: Running SQL for over-gen candidates...")
                    n_extra = self._execute_and_add_to_pool(overgen_problems, extra_responses)
                    print(f"         Added {n_extra} over-gen candidates")
                else:
                    print(f"\n[Skip] Over-gen: All problems have valid_size > {K//2}, no over-gen needed")

            # Step 4: Verify all unscored valid
            if self.use_verifier:
                print(f"\n[vLLM #{'3' if self.rollout_multiplier > 1 else '2'}] LLM-Verify: Scoring candidates with LLM confidence...")
                self._verify_unscored_in_pools(problems)
            else:
                print(f"\n[Skip] LLM-Verify: use_verifier=False")

            # Step 5: Mark invalid as 0, set top_k
            for problem in problems:
                problem['pool'].mark_invalid_zero()
                problem['top_k_candidates'] = problem['pool'].get_top_k_valid(K)
                problem['n_valid'] = problem['pool'].valid_size

            # Summary
            total_valid = sum(p['pool'].valid_size for p in problems)
            print(f"\n{'─'*40}")
            print(f"Round 0 Summary: avg valid = {total_valid/len(problems):.1f}")

        else:
            # ===== Round 1+: Target selection + mutation =====
            # Operations: [vLLM #1] TargetSelect → [vLLM #2] Mutation → [CPU] Execute → [vLLM #3?] Over-gen → [CPU] Execute → [vLLM #4] Verify
            num_groups = K // M
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}/{T-1}")
            print(f"{'='*60}")
            print(f"\n=== Round {iteration}: {num_groups} groups × {M} outputs ===")
            print(f"Operations: TargetSelect → Mutation → Execute → [Over-gen?] → LLM-Verify")

            # Step 1: Build target selection prompts - always num_groups prompts per problem
            target_prompts = []
            target_metadata = []

            n_skipped_consistent = 0
            n_skipped_empty = 0
            for prob_idx, problem in enumerate(problems):
                if self.skip_mutation_if_consistent and problem.get('is_consistent', False):
                    n_skipped_consistent += 1
                    continue

                pool = problem['pool']
                if pool.size == 0:
                    n_skipped_empty += 1
                    continue

                # Get top num_groups by confidence (valid first, then invalid)
                base_candidates = pool.get_top_k(num_groups)

                for group_idx, base_cand in enumerate(base_candidates):
                    prompt = build_target_selection_prompt(
                        question=problem['orig_prompt'],
                        sql=base_cand.get('sql', ''),
                        exec_status=self.get_status_string(base_cand.get('exec_info', {}))
                    )
                    target_prompts.append(self.render_prompt(prompt))
                    target_metadata.append({
                        'prob_idx': prob_idx,
                        'base_cand': base_cand,
                        'group_idx': group_idx,
                    })

            if n_skipped_consistent > 0 or n_skipped_empty > 0:
                print(f"         Skipped: {n_skipped_consistent} consistent, {n_skipped_empty} empty pools")

            if not target_prompts:
                print("[Skip] No candidates to mutate")
                return problems

            # Step 2: Target selection (1 vllm call)
            print(f"\n[vLLM #1] TargetSelect: Selecting mutation targets for {len(target_prompts)} groups...")
            from vllm import SamplingParams
            target_params = SamplingParams(n=1, temperature=0.1, max_tokens=32)
            target_outputs = self.llm.generate(target_prompts, target_params)

            # Parse targets
            mutation_prompts = []
            mutation_metadata = []
            target_counts = {}
            n_none = 0
            for output, meta in zip(target_outputs, target_metadata):
                target = parse_target_selection(output.outputs[0].text)
                if target == "NONE" and not self.force_mutation:
                    n_none += 1
                    continue
                if target == "NONE":
                    target = "GENERAL"

                target_counts[target] = target_counts.get(target, 0) + 1
                prompt = self.build_prompt(
                    problems[meta['prob_idx']], iteration,
                    base_candidate=meta['base_cand'],
                    mutation_target=target
                )
                mutation_prompts.append(prompt)
                mutation_metadata.append({**meta, 'target': target})

            # Log target distribution
            target_dist = ", ".join(f"{k}:{v}" for k, v in sorted(target_counts.items()))
            print(f"         Targets: {target_dist}" + (f", NONE:{n_none}" if n_none > 0 else ""))

            if not mutation_prompts:
                print("[Skip] All NONE, no mutations")
                return problems

            # Step 3: Generate mutations (1 vllm call)
            print(f"\n[vLLM #2] Mutation: Generating {len(mutation_prompts)} × {M} = {len(mutation_prompts)*M} candidates...")
            mutation_params = SamplingParams(n=M, temperature=temperature, max_tokens=max_tokens)
            mutation_outputs = self.llm.generate(mutation_prompts, mutation_params)

            # Step 4: Execute and add to pool
            print(f"[CPU] Execute: Running SQL and adding mutations to pool...")
            n_mutations = self._execute_mutations_to_pool(problems, mutation_outputs, mutation_metadata)
            print(f"         Added {n_mutations} mutation candidates")

            # Step 5: Over-gen if needed (per-problem)
            if self.rollout_multiplier > 1:
                # Only over-gen for problems with valid_size <= K // 2
                overgen_prompts = []
                overgen_metadata = []
                for prob_idx, problem in enumerate(problems):
                    if problem['pool'].valid_size <= K // 2:
                        best = problem['pool'].get_best_base()
                        if best:
                            prompt = self.build_prompt(problem, iteration, base_candidate=best, mutation_target="GENERAL")
                            overgen_prompts.append(prompt)
                            overgen_metadata.append({'prob_idx': prob_idx, 'target': 'GENERAL'})

                if overgen_prompts:
                    extra_K = (self.rollout_multiplier - 1) * K
                    print(f"\n[vLLM #3] Over-gen: {len(overgen_prompts)} problems with valid_size <= {K//2}")
                    print(f"         Generating {extra_K} more candidates each...")
                    extra_params = SamplingParams(n=extra_K, temperature=temperature, max_tokens=max_tokens)
                    extra_outputs = self.llm.generate(overgen_prompts, extra_params)
                    print(f"[CPU] Execute: Running SQL for over-gen candidates...")
                    n_extra = self._execute_mutations_to_pool(problems, extra_outputs, overgen_metadata)
                    print(f"         Added {n_extra} over-gen candidates")
                else:
                    print(f"\n[Skip] Over-gen: All problems have valid_size > {K//2}")

            # Step 6: Verify all unscored valid (1 vllm call)
            if self.use_verifier:
                vllm_num = '4' if self.rollout_multiplier > 1 else '3'
                print(f"\n[vLLM #{vllm_num}] LLM-Verify: Scoring candidates with LLM confidence...")
                self._verify_unscored_in_pools(problems)
            else:
                print(f"\n[Skip] LLM-Verify: use_verifier=False")

            # Step 7: Update top_k (valid only for final output)
            for problem in problems:
                problem['pool'].mark_invalid_zero()
                problem['top_k_candidates'] = problem['pool'].get_top_k_valid(K)
                problem['n_valid'] = problem['pool'].valid_size

            # Summary
            total_valid = sum(p['pool'].valid_size for p in problems)
            print(f"\n{'─'*40}")
            print(f"Round {iteration} Summary: avg valid in pool = {total_valid/len(problems):.1f}")

            # Finalize on last iteration
            if iteration == T - 1:
                self._finalize_top_k(problems, K, M, iteration)

        return problems

    def _execute_and_add_to_pool(self, problems: List[Dict], responses: List[List[str]]) -> int:
        """Execute SQL in parallel and add to pools. Returns total added."""
        total_added = 0
        for prob_idx, (problem, resps) in enumerate(zip(problems, responses)):
            pool = problem['pool']
            db_path = problem.get('db_path')

            # Execute in parallel using sql_utils.execute_candidates_parallel (via base class)
            if db_path:
                exec_infos = self.execute_parallel(resps, db_path, timeout=self.exec_timeout)
            else:
                exec_infos = [{'sql': self.extract_sql(resp)} for resp in resps]

            # Add to pool
            for resp, exec_info in zip(resps, exec_infos):
                sql = exec_info.get('sql', '')
                skel = extract_skeleton(sql)
                cand = {
                    'sql': sql,
                    'raw_response': resp,
                    'skeleton': skel,
                    'exec_info': exec_info,
                }
                if pool.add(cand):
                    total_added += 1

        return total_added

    def _execute_mutations_to_pool(self, problems: List[Dict], outputs, metadata: List[Dict]) -> int:
        """Execute mutation outputs in parallel and add to pools. Returns total added."""
        from collections import defaultdict

        # Step 1: Group by prob_idx
        grouped = defaultdict(list)  # prob_idx -> [(raw_text, target), ...]
        for output, meta in zip(outputs, metadata):
            prob_idx = meta['prob_idx']
            target = meta.get('target', 'GENERAL')
            for out in output.outputs:
                grouped[prob_idx].append((out.text, target))

        if not grouped:
            return 0

        # Step 2: Execute per problem using execute_parallel
        total_added = 0
        for prob_idx, items in grouped.items():
            problem = problems[prob_idx]
            pool = problem['pool']
            db_path = problem.get('db_path')

            # Extract responses for parallel execution
            responses = [item[0] for item in items]

            # Execute in parallel using sql_utils.execute_candidates_parallel (via base class)
            if db_path:
                exec_infos = self.execute_parallel(responses, db_path, timeout=self.exec_timeout)
            else:
                exec_infos = [{'sql': self.extract_sql(resp)} for resp in responses]

            # Add to pool
            for (raw_text, target), exec_info in zip(items, exec_infos):
                cand = {
                    'sql': exec_info.get('sql', ''),
                    'raw_response': raw_text,
                    'exec_info': exec_info,
                    'mutation_target': target,
                }
                if pool.add(cand):
                    total_added += 1

        return total_added

    def _verify_unscored_in_pools(self, problems: List[Dict]):
        """Run LLM verifier on all unscored valid candidates in pools."""
        unscored_lists = [p['pool'].get_unscored_valid() for p in problems]
        total_unscored = sum(len(u) for u in unscored_lists)

        if total_unscored == 0:
            print(f"         No unscored candidates to verify")
            return

        print(f"         Scoring {total_unscored} valid candidates with LLM verifier...")
        scored_lists = self._run_verifier(problems, unscored_lists)

        # Count scored candidates
        total_scored = sum(len(s) for s in scored_lists)
        print(f"         Scored {total_scored} candidates")

        for problem, scored in zip(problems, scored_lists):
            problem['pool'].update_scores(scored)

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print skeleton-specific configuration."""
        print(f"\n{'='*60}")
        print(f"Skeleton-Based Self-Evolve Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  K (candidates per iteration): {K}")
        print(f"  M (selected for next): {M}")
        print(f"  T (total iterations): {T}")
        print(f"  Temperature: {temperature}")
        if self.first_round_temperature is not None:
            print(f"  First round temperature: {self.first_round_temperature}")
        print(f"  Use LLM skeleton: {self.use_llm_skeleton}")
        print(f"  Use verifier: {self.use_verifier}")
        print(f"  Skip mutation if consistent: {self.skip_mutation_if_consistent}")
        print(f"  Consistency threshold: {self.consistency_threshold}")
        print(f"  Only mutate valid: {self.only_mutate_valid}")
        print(f"  Force mutation: {self.force_mutation}")
        print(f"  Rollout multiplier: {self.rollout_multiplier}")
        print(f"{'='*60}\n")


# Convenience function
def skeleton_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    data_source: str = "spider-dev",
    # Generation parameters
    K: int = 8,
    M: int = 4,
    T: int = 5,
    temperature: float = 0.8,
    max_tokens: int = 2048,
    # Model parameters
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    resume: bool = False,
    # Skeleton extraction
    use_llm_skeleton: bool = False,
    # Verifier
    use_verifier: bool = True,
    verifier_temperature: float = DEFAULT_VERIFIER_TEMPERATURE,
    verifier_max_tokens: int = DEFAULT_VERIFIER_MAX_TOKENS,
    # Temperature control
    first_round_temperature: float = None,
    # Consistency check
    consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
    valid_ratio_threshold: float = DEFAULT_VALID_RATIO_THRESHOLD,
    skip_mutation_if_consistent: bool = True,
    # Execution
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    # Result-oriented mutation strategy (NEW)
    only_mutate_valid: bool = True,
    force_mutation: bool = False,
    # Over-sampling strategy (NEW)
    rollout_multiplier: int = 1,
    **dataset_kwargs
):
    """
    Run skeleton self-evolve loop.

    Args:
        model_name: Model path
        dataset_loader: Dataset loader function
        output_dir: Output directory
        data_source: Dataset source (spider-dev, bird, etc.)
        K: Candidates per iteration
        M: Candidates to select for next round
        T: Total iterations
        temperature: Sampling temperature
        max_tokens: Max tokens
        tp_size: Tensor parallel size
        dtype: Model dtype
        seed: Random seed
        resume: Resume from checkpoint
        use_llm_skeleton: Use LLM for skeleton extraction
        use_verifier: Use LLM verifier
        verifier_temperature: Verifier temperature
        verifier_max_tokens: Verifier max tokens
        first_round_temperature: Temperature for round 0 (None = use default)
        consistency_threshold: Min skeleton/result consistency to skip mutation
        valid_ratio_threshold: Min ratio of syntax-valid candidates
        skip_mutation_if_consistent: Skip mutation for consistent problems
        exec_timeout: SQL execution timeout
        only_mutate_valid: Only select valid candidates (syntax_valid AND has_result) for mutation
        force_mutation: Force mutation even when LLM selects NONE
        rollout_multiplier: Over-generate N*K candidates when valid <= K//2 (default 1 = no over-sampling)
    """
    evolve = SkeletonSelfEvolve(
        model_name=model_name,
        use_llm_skeleton=use_llm_skeleton,
        use_verifier=use_verifier,
        verifier_temperature=verifier_temperature,
        verifier_max_tokens=verifier_max_tokens,
        first_round_temperature=first_round_temperature,
        consistency_threshold=consistency_threshold,
        valid_ratio_threshold=valid_ratio_threshold,
        skip_mutation_if_consistent=skip_mutation_if_consistent,
        exec_timeout=exec_timeout,
        only_mutate_valid=only_mutate_valid,
        force_mutation=force_mutation,
        rollout_multiplier=rollout_multiplier,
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
