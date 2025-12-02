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
import yaml
from typing import List, Dict, Any, Optional
from tqdm import tqdm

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


# ============================================================
# Configuration Loading
# ============================================================

def load_llm_config() -> Dict:
    """Load LLM config from yaml file."""
    config_path = os.path.join(os.path.dirname(__file__), '../../config/llm_config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


# Load config once at module level
_LLM_CONFIG = load_llm_config()

# Default values from config
DEFAULT_SKELETON_TEMPERATURE = _LLM_CONFIG.get('skeleton_extraction', {}).get('temperature', 0.3)
DEFAULT_SKELETON_MAX_TOKENS = _LLM_CONFIG.get('skeleton_extraction', {}).get('max_tokens', 512)
DEFAULT_VERIFIER_TEMPERATURE = _LLM_CONFIG.get('verifier', {}).get('temperature', 0.1)
DEFAULT_VERIFIER_MAX_TOKENS = _LLM_CONFIG.get('verifier', {}).get('max_tokens', 256)
DEFAULT_EXEC_TIMEOUT = _LLM_CONFIG.get('sql_execution', {}).get('timeout', 30.0)


# ============================================================
# Shared Verifier Function (used by both skeleton and constrained)
# ============================================================

def run_verifier_batch(
    llm,
    problems: List[Dict],
    all_candidates: List[List[Dict]],
    render_prompt_fn,
    get_status_string_fn,
    verifier_temperature: float = None,
    verifier_max_tokens: int = None,
) -> List[List[Dict]]:
    """
    Run LLM verifier on all candidates (shared by skeleton and constrained).

    Args:
        llm: vLLM engine instance
        problems: List of problem dicts
        all_candidates: List of candidate lists (one per problem)
        render_prompt_fn: Function to render prompt to chat format
        get_status_string_fn: Function to get execution status string
        verifier_temperature: Temperature for verifier (default from config)
        verifier_max_tokens: Max tokens for verifier (default from config)

    Returns:
        Updated candidate lists with confidence scores added
    """
    from vllm import SamplingParams

    # Use config defaults if not specified
    if verifier_temperature is None:
        verifier_temperature = DEFAULT_VERIFIER_TEMPERATURE
    if verifier_max_tokens is None:
        verifier_max_tokens = DEFAULT_VERIFIER_MAX_TOKENS

    # Build all prompts at once
    all_prompts = []
    prompt_to_idx = []  # Track (problem_idx, cand_idx) for each prompt

    for prob_idx, (problem, candidates) in enumerate(zip(problems, all_candidates)):
        question = problem['orig_prompt']
        for cand_idx, cand in enumerate(candidates):
            sql = cand.get('sql', '')
            exec_status = get_status_string_fn(cand.get('exec_info', {}))

            prompt = build_verifier_prompt(question, sql, exec_status)
            chat_prompt = render_prompt_fn(prompt)
            all_prompts.append(chat_prompt)
            prompt_to_idx.append((prob_idx, cand_idx))

    if not all_prompts:
        return all_candidates

    # Single batch LLM call for all confidence scoring
    print(f"Running verifier on {len(all_prompts)} candidates...")
    sampling_params = SamplingParams(
        n=1,
        temperature=verifier_temperature,
        max_tokens=verifier_max_tokens
    )
    outputs = llm.generate(all_prompts, sampling_params)

    # Assign scores back to candidates
    for output, (prob_idx, cand_idx) in zip(outputs, prompt_to_idx):
        response = output.outputs[0].text
        scores = parse_verifier_score(response)
        all_candidates[prob_idx][cand_idx]['confidence'] = scores['confidence']
        all_candidates[prob_idx][cand_idx]['verifier_scores'] = scores

    return all_candidates


def extract_skeleton(sql: str) -> str:
    """
    Extract structural skeleton from SQL.
    Keeps clause structure, replaces specific values with placeholders.

    Args:
        sql: SQL query string

    Returns:
        Skeleton template string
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


# Alias for backward compatibility
extract_skeleton_simple = extract_skeleton


# ============================================================
# Consistency Check
# ============================================================

# Default thresholds from config
# Note: Higher thresholds make mutation more likely to happen
# - valid_ratio_threshold: min ratio of valid candidates (syntax_valid AND has_result)
# - consistency_threshold: min result consistency to SKIP mutation
DEFAULT_VALID_RATIO_THRESHOLD = _LLM_CONFIG.get('consistency', {}).get('valid_ratio_threshold', 0.9)
DEFAULT_CONSISTENCY_THRESHOLD = _LLM_CONFIG.get('consistency', {}).get('consistency_threshold', 0.9)


def check_consistency(
    candidates: List[Dict],
    consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
    valid_ratio_threshold: float = DEFAULT_VALID_RATIO_THRESHOLD,
) -> tuple:
    """
    Check if candidates are consistent enough to skip mutation.

    Simplified logic (removed skeleton_consistency):
    - valid = syntax_valid AND has_result
    - Check valid_ratio and result_consistency only

    Args:
        candidates: List of dicts with 'sql', 'exec_info', 'skeleton'
        consistency_threshold: Min result consistency to be considered consistent
        valid_ratio_threshold: Min ratio of valid candidates (syntax_valid AND has_result)

    Returns:
        (is_consistent, majority_skeleton, stats)
    """
    from collections import Counter

    # Valid = syntax_valid AND has_result
    valid_cands = [c for c in candidates
                   if c.get('exec_info', {}).get('syntax_valid', False)
                   and c.get('exec_info', {}).get('has_result', False)]

    if not valid_cands:
        return False, "", {"valid_ratio": 0, "result_consistency": 0, "n_valid": 0, "n_total": len(candidates)}

    valid_ratio = len(valid_cands) / len(candidates)

    # Check result consistency (among valid candidates only)
    result_hashes = [c.get('exec_info', {}).get('result_hash', 0) for c in valid_cands]
    result_counter = Counter(result_hashes)
    _, result_majority_count = result_counter.most_common(1)[0]
    result_consistency = result_majority_count / len(valid_cands)

    # Get majority skeleton (still useful for mutation targeting, but not for consistency check)
    skeletons = [c.get('skeleton', '') for c in valid_cands]
    skeleton_counter = Counter(skeletons)
    majority_skeleton, _ = skeleton_counter.most_common(1)[0] if skeletons else ("", 0)

    stats = {
        "valid_ratio": valid_ratio,
        "result_consistency": result_consistency,
        "n_valid": len(valid_cands),
        "n_total": len(candidates),
    }

    # Simplified consistency check:
    # 1. High valid ratio (syntax correct AND has result)
    # 2. High result consistency
    is_consistent = (
        valid_ratio >= valid_ratio_threshold and
        result_consistency >= consistency_threshold
    )

    return is_consistent, majority_skeleton, stats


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
        Run single skeleton-based iteration.

        New logic (K//M prompts):
        - Round 0: Generate K candidates (elicit), extract skeleton
        - Round 1+: Create K//M prompts, each with a different base (by score)
                    Each prompt generates M outputs, total = K
                    Mutation target is GENERAL (can improve any part, or keep as is)
                    Sampling pool is ALL history (no context window)

        Args:
            problems: List of problems
            K: Total candidates to generate
            M: Number of outputs per prompt
            temperature: Sampling temperature
            max_tokens: Max tokens
            iteration: Current iteration

        Returns:
            Updated problems
        """
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)

        if iteration == 0:
            # Round 0: Elicit, generate K candidates
            requests = []
            for problem in problems:
                prompt = self.build_prompt(problem, iteration)
                requests.append(prompt)

            # Use first_round_temperature if set
            round_0_temp = self.first_round_temperature if self.first_round_temperature is not None else temperature

            print("\n=== Round 0: Elicit ===")
            print(f"Temperature: {round_0_temp}" + (" (first_round_temperature)" if self.first_round_temperature is not None else ""))
            print(f"First prompt:\n{requests[0][:1500]}...")
            print("=" * 50)

            print(f"Generating {K} candidates...")
            all_responses = self.generate_candidates(requests, K, round_0_temp, max_tokens)

            print("\n=== First response example ===")
            print(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
            print("=" * 50)

            # Process responses: extract SQL, execute, extract skeleton for EACH candidate
            all_candidates = []
            best_sqls_for_skeleton = []
            skeleton_problem_indices = []

            for prob_idx, (problem, responses) in enumerate(zip(problems, all_responses)):
                db_path = problem.get('db_path')

                candidates = []
                for resp in responses:
                    sql = self.extract_sql(resp)
                    skel = extract_skeleton(sql)  # Extract skeleton for each candidate
                    exec_info = {}
                    if db_path and os.path.exists(db_path):
                        exec_info = self.execute_sql(db_path, sql, self.exec_timeout)

                    candidates.append({
                        'sql': sql,
                        'raw_response': resp,
                        'skeleton': skel,  # Store skeleton in candidate
                        'exec_info': exec_info,
                    })

                # Check consistency and extract majority skeleton
                is_consistent, majority_skeleton, consistency_stats = check_consistency(
                    candidates,
                    consistency_threshold=self.consistency_threshold,
                    valid_ratio_threshold=self.valid_ratio_threshold,
                )

                # Set problem skeleton from majority (or best if using LLM)
                if self.use_llm_skeleton:
                    valid_cands = [c for c in candidates if c.get('exec_info', {}).get('syntax_valid')]
                    if valid_cands:
                        best = max(valid_cands, key=lambda x: (
                            x.get('exec_info', {}).get('has_result', False),
                            x.get('exec_info', {}).get('num_rows', 0)
                        ))
                        best_sqls_for_skeleton.append(best['sql'])
                        skeleton_problem_indices.append(prob_idx)
                else:
                    problem['skeleton'] = majority_skeleton if majority_skeleton else extract_skeleton(candidates[0]['sql']) if candidates else ""

                problem['is_consistent'] = is_consistent
                problem['consistency_stats'] = consistency_stats
                all_candidates.append(candidates)

            # Batch extract skeletons with LLM (if enabled)
            if self.use_llm_skeleton and best_sqls_for_skeleton:
                skeletons = self._extract_skeletons_batch(best_sqls_for_skeleton)
                for prob_idx, skeleton in zip(skeleton_problem_indices, skeletons):
                    problems[prob_idx]['skeleton'] = skeleton

            # Run verifier
            if self.use_verifier:
                all_candidates = self._run_verifier(problems, all_candidates)

            # Update problems
            for prob_idx, (problem, candidates, responses) in enumerate(zip(problems, all_candidates, all_responses)):
                problem['selected_candidates'] = self.select_candidates(candidates, M)
                history = problem.get('candidate_history', [])
                history.append(candidates)
                problem['candidate_history'] = history
                problem['candidates'] = responses

                # Set top_k_candidates for Round 0 (all K candidates, sorted by confidence)
                sorted_cands = sorted(
                    candidates,
                    key=lambda x: (
                        x.get('confidence', 0),
                        1 if x.get('exec_info', {}).get('has_result') else 0,
                        1 if x.get('exec_info', {}).get('syntax_valid') else 0
                    ),
                    reverse=True
                )
                problem['top_k_candidates'] = sorted_cands[:K]
                assert len(problem['top_k_candidates']) == K, \
                    f"Problem {prob_idx}: Round 0 has {len(problem['top_k_candidates'])} candidates, expected {K}"

            # Log consistency summary
            n_consistent = sum(1 for p in problems if p.get('is_consistent', False))
            print(f"\nRound 0 Summary: {n_consistent}/{len(problems)} problems are consistent")

        else:
            # Round 1+: LLM selects target, then generate mutations
            # New logic:
            # 1. K//M groups, each group has M candidates
            # 2. For each group, LLM selects a target (including NONE)
            # 3. If NONE selected, skip mutation for that group
            # 4. Final output: top-K scored SQL from all history

            num_groups = K // M
            outputs_per_group = M

            # Check consistency status
            n_consistent = sum(1 for p in problems if p.get('is_consistent', False))
            n_needs_mutation = len(problems) - n_consistent
            print(f"\n=== Round {iteration}: {num_groups} groups × {outputs_per_group} outputs ===")
            print(f"Consistent: {n_consistent}, Needs mutation: {n_needs_mutation}")

            # Early stop if all consistent and skip_mutation_if_consistent is True
            if self.skip_mutation_if_consistent and n_needs_mutation == 0:
                print("All problems consistent, skipping mutation rounds.")
                # Still need to do Step 4 on last iteration
                T = kwargs.get('T', 5)
                is_last_iteration = (iteration == T - 1)
                if is_last_iteration:
                    self._finalize_top_k(problems, K, M, iteration)
                return problems

            print(f"LLM will select mutation target for each group (including NONE to skip)")

            # Step 1: Prepare base candidates for target selection
            target_selection_requests = []
            target_selection_metadata = []  # (prob_idx, base_cand)

            for prob_idx, problem in enumerate(problems):
                # Skip consistent problems if configured
                if self.skip_mutation_if_consistent and problem.get('is_consistent', False):
                    continue

                # Get ALL candidates from history
                candidate_history = problem.get('candidate_history', [])
                all_history_candidates = []
                for round_cands in candidate_history:
                    all_history_candidates.extend(round_cands)

                if not all_history_candidates:
                    continue

                # Sort by confidence/exec success
                def sort_key(c):
                    conf = c.get('confidence', 0)
                    exec_info = c.get('exec_info', {})
                    has_result = 1 if exec_info.get('has_result') else 0
                    syntax_valid = 1 if exec_info.get('syntax_valid') else 0
                    return (conf, has_result, syntax_valid)

                sorted_cands = sorted(all_history_candidates, key=sort_key, reverse=True)

                # Build target selection prompts for each group
                for group_idx in range(num_groups):
                    base_idx = group_idx % len(sorted_cands)
                    base_cand = sorted_cands[base_idx]

                    prompt = build_target_selection_prompt(
                        question=problem['orig_prompt'],
                        sql=base_cand.get('sql', ''),
                        exec_status=self.get_status_string(base_cand.get('exec_info', {}))
                    )
                    chat_prompt = self.render_prompt(prompt)
                    target_selection_requests.append(chat_prompt)
                    target_selection_metadata.append({
                        'prob_idx': prob_idx,
                        'base_cand': base_cand,
                        'group_idx': group_idx,
                    })

            if not target_selection_requests:
                print("No candidates to mutate")
                return problems

            # Step 2: LLM selects targets
            print(f"Selecting targets for {len(target_selection_requests)} groups...")
            from vllm import SamplingParams

            target_selection_params = SamplingParams(
                n=1,
                temperature=_LLM_CONFIG.get('target_selection', {}).get('temperature', 0.1),
                max_tokens=_LLM_CONFIG.get('target_selection', {}).get('max_tokens', 32)
            )
            target_outputs = self.llm.generate(target_selection_requests, target_selection_params)

            # Parse selected targets
            mutation_groups = []  # Groups that need mutation
            keep_groups = []  # Groups where NONE was selected (keep base candidate)
            none_count = 0

            for output, meta in zip(target_outputs, target_selection_metadata):
                response = output.outputs[0].text
                selected_target = parse_target_selection(response)

                if selected_target == "NONE":
                    none_count += 1
                    # Keep the base candidate instead of mutating
                    keep_groups.append({
                        **meta,
                        'keep_original': True,
                    })
                else:
                    mutation_groups.append({
                        **meta,
                        'target': selected_target,
                    })

            print(f"Target selection: {len(mutation_groups)} groups to mutate, {none_count} groups kept as-is (NONE)")

            # Step 3: Collect candidates - both mutations and kept originals
            problem_new_candidates = {i: [] for i in range(len(problems))}

            # 3a: Add kept base candidates (NONE groups)
            for group in keep_groups:
                prob_idx = group['prob_idx']
                base_cand = group['base_cand']
                # Mark as kept (not mutated)
                kept_cand = {**base_cand, 'mutation_target': 'NONE_KEPT'}
                problem_new_candidates[prob_idx].append(kept_cand)

            # 3b: Generate mutations for non-NONE groups
            if mutation_groups:
                mutation_requests = []
                mutation_metadata = []

                for group in mutation_groups:
                    prob_idx = group['prob_idx']
                    problem = problems[prob_idx]
                    base_cand = group['base_cand']
                    target = group['target']

                    prompt = self.build_prompt(
                        problem, iteration,
                        base_candidate=base_cand,
                        mutation_target=target
                    )
                    mutation_requests.append(prompt)
                    mutation_metadata.append(group)

                # Print first mutation prompt
                if mutation_requests:
                    print(f"\n=== First mutation prompt (target: {mutation_metadata[0]['target']}) ===")
                    print(mutation_requests[0][:1500] + "..." if len(mutation_requests[0]) > 1500 else mutation_requests[0])
                    print("=" * 50)

                # Generate M outputs per mutation prompt
                print(f"Generating {len(mutation_requests)} prompts × {outputs_per_group} outputs...")
                mutation_params = SamplingParams(
                    n=outputs_per_group,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                mutation_outputs = self.llm.generate(mutation_requests, mutation_params)

                # Process mutation outputs
                for output, meta in zip(mutation_outputs, mutation_metadata):
                    prob_idx = meta['prob_idx']
                    problem = problems[prob_idx]
                    db_path = problem.get('db_path')

                    for out in output.outputs:
                        resp = out.text
                        sql = self.extract_sql(resp)
                        exec_info = {}
                        if db_path and os.path.exists(db_path):
                            exec_info = self.execute_sql(db_path, sql, self.exec_timeout)

                        problem_new_candidates[prob_idx].append({
                            'sql': sql,
                            'raw_response': resp,
                            'exec_info': exec_info,
                            'mutation_target': meta['target'],
                        })

            # 3c: Run verifier on ALL new candidates (both kept and mutated)
            if self.use_verifier:
                all_candidates_list = [problem_new_candidates[i] for i in range(len(problems))]
                # Only verify candidates that don't already have confidence scores
                for prob_idx, cands in enumerate(all_candidates_list):
                    needs_verify = [c for c in cands if 'confidence' not in c]
                    if needs_verify:
                        all_candidates_list[prob_idx] = needs_verify
                    else:
                        all_candidates_list[prob_idx] = []

                verified_list = self._run_verifier(problems, all_candidates_list)

                # Merge back
                for prob_idx in range(len(problems)):
                    verified = verified_list[prob_idx]
                    original = problem_new_candidates[prob_idx]
                    # Replace candidates that were verified
                    already_verified = [c for c in original if 'confidence' in c]
                    problem_new_candidates[prob_idx] = already_verified + verified

            # Step 4: Update candidate_history and select top-K from ALL history
            total_new = 0
            for prob_idx, problem in enumerate(problems):
                new_candidates = problem_new_candidates[prob_idx]

                # Add new candidates to history
                if new_candidates:
                    history = problem.get('candidate_history', [])
                    history.append(new_candidates)
                    problem['candidate_history'] = history
                    total_new += len(new_candidates)

                # CRITICAL FIX: Select top-K from ALL history, not just this round
                all_history_candidates = []
                for round_cands in problem.get('candidate_history', []):
                    all_history_candidates.extend(round_cands)

                # Sort by confidence (descending), then by exec success
                assert all_history_candidates, f"Problem {prob_idx}: no candidates in history!"
                sorted_all = sorted(
                    all_history_candidates,
                    key=lambda x: (
                        x.get('confidence', 0),
                        1 if x.get('exec_info', {}).get('has_result') else 0,
                        1 if x.get('exec_info', {}).get('syntax_valid') else 0
                    ),
                    reverse=True
                )
                # Take top-K candidates
                top_k = sorted_all[:K]
                assert len(top_k) == K, \
                    f"Problem {prob_idx}: has {len(top_k)} candidates, expected {K}. History has {len(all_history_candidates)} total."
                problem['candidates'] = [
                    c.get('raw_response', c.get('sql', '')) for c in top_k
                ]
                problem['top_k_candidates'] = top_k

            print(f"✓ This round: {total_new} new candidates ({len(keep_groups)} kept + {total_new - len(keep_groups)} mutated)")
            print(f"✓ Each problem now has top-{K} candidates selected from all history")

            # Step 4: Select top-K from ALL history (only on last iteration)
            T = kwargs.get('T', 5)
            is_last_iteration = (iteration == T - 1)

            if is_last_iteration:
                self._finalize_top_k(problems, K, M, iteration)

        return problems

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
