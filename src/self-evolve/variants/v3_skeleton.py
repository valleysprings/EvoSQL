"""
Skeleton-Based Self-Evolve (Refactored).

Key architecture:
- Two unified operators:
  1. Execute: Generate → SQL extraction → Execute → Add to pool (with skeleton)
  2. ScoreAndTarget: LLM scoring + mutation target selection (one vLLM call)

Flow:
- Round 0: Elicit → Execute → ScoreAndTarget
- Round 1+: Mutate (using targets from previous round) → Execute → ScoreAndTarget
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
    build_mutation_prompt,
    build_score_and_target_prompt,
    parse_score_and_target,
    MUTATION_TARGETS,
)
from core.base_evolve import BaseSelfEvolve
from base.candidate_pool import CandidatePool
from utils.parser.skeleton import (
    extract_skeleton,
    check_consistency,
    DEFAULT_VERIFIER_TEMPERATURE,
    DEFAULT_VERIFIER_MAX_TOKENS,
    DEFAULT_EXEC_TIMEOUT,
    DEFAULT_VALID_RATIO_THRESHOLD,
    DEFAULT_CONSISTENCY_THRESHOLD,
)


class SkeletonSelfEvolve(BaseSelfEvolve):
    """
    Skeleton-Based implementation with unified operators.

    Two core operators:
    1. _execute_to_pool: Execute SQL and add to pool (with skeleton extraction)
    2. _score_and_select_targets: Combined scoring + target selection

    Flow per round:
    - Round 0: Elicit → Execute → ScoreAndTarget
    - Round 1+: Mutate → Execute → ScoreAndTarget

    Supports dual-model mode:
    - generator_llm: For elicit/mutation (main model)
    - critic_llm: For scoring/target selection (can be separate model)
    """

    def __init__(
        self,
        model_name: str,
        # Dual model support
        critic_model_name: str = None,
        critic_tp_size: int = 1,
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
        # Mutation strategy
        force_mutation: bool = False,
        # Over-sampling strategy
        rollout_multiplier: int = 1,
        # Debug mode
        debug: bool = False,
        debug_log_dir: str = 'logs/debug',
        **kwargs
    ):
        """
        Initialize skeleton-based self-evolve.

        Args:
            model_name: Model path for generator (elicit/mutation)
            critic_model_name: Model path for critic (scoring). If None, uses model_name.
            critic_tp_size: Tensor parallel size for critic model (default 1 for single GPU)
            use_llm_skeleton: Use LLM for skeleton extraction
            use_verifier: Use LLM verifier for confidence scoring
            verifier_temperature: Temperature for verifier generation
            verifier_max_tokens: Max tokens for verifier response
            first_round_temperature: Temperature for round 0 (None = use default)
            consistency_threshold: Min skeleton/result consistency to skip mutation
            valid_ratio_threshold: Min ratio of syntax-valid candidates
            skip_mutation_if_consistent: Skip mutation for consistent problems
            exec_timeout: SQL execution timeout
            force_mutation: Force mutation even when LLM selects NONE (use GENERAL target)
            rollout_multiplier: Generate N*K candidates when valid <= K//2 (default 1 = no over-sampling)
            debug: Enable on-the-fly debug detection of high-confidence wrong predictions
            debug_log_dir: Directory for debug logs
            **kwargs: Additional args
        """
        super().__init__(model_name, **kwargs)

        # Dual model support
        self.critic_model_name = critic_model_name
        self.critic_tp_size = critic_tp_size
        self.use_dual_model = critic_model_name is not None and critic_model_name != model_name
        self.critic_llm = None  # Will be initialized in setup()

        self.use_llm_skeleton = use_llm_skeleton
        self.use_verifier = use_verifier
        self.verifier_temperature = verifier_temperature
        self.verifier_max_tokens = verifier_max_tokens
        self.first_round_temperature = first_round_temperature
        self.consistency_threshold = consistency_threshold
        self.valid_ratio_threshold = valid_ratio_threshold
        self.skip_mutation_if_consistent = skip_mutation_if_consistent
        self.exec_timeout = exec_timeout
        self.force_mutation = force_mutation
        self.rollout_multiplier = rollout_multiplier

        # Debug mode
        self.debug = debug
        self.debug_log_dir = debug_log_dir
        self.debug_config = {}  # Will be set in evolve_loop
        self.debugger = None
        # Debugger initialization is deferred to evolve_loop when we have dataset info

    def setup(self):
        """Initialize model(s) and tokenizer(s)."""
        from transformers import AutoTokenizer
        from config import create_llm

        # Load main tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            local_files_only=True
        )

        # Load generator model
        print(f"Loading generator model: {self.model_name}")
        self.llm = create_llm(
            model_name=self.model_name,
            tp_size=self.tp_size,
            dtype=self.dtype,
            seed=self.seed
        )

        # Load critic model if different
        if self.use_dual_model:
            print(f"Loading critic model: {self.critic_model_name} (tp_size={self.critic_tp_size})")
            self.critic_llm = create_llm(
                model_name=self.critic_model_name,
                tp_size=self.critic_tp_size,
                dtype=self.dtype,
                seed=self.seed
            )
            print(f"✓ Dual model mode enabled: generator + critic")
        else:
            # Use same model for both
            self.critic_llm = self.llm
            if self.critic_model_name:
                print(f"Using single model for both generation and scoring")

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

    # ==========================================================================
    # OPERATOR 1: Execute - Unified execution and pool management
    # ==========================================================================

    def _execute_to_pool(
        self,
        problems: List[Dict],
        responses_or_outputs,
        metadata: List[Dict] = None,
        source: str = "elicit"
    ) -> int:
        """
        Unified Execute Operator: Execute SQL and add to pool.

        Handles both:
        - Round 0 elicit responses: List[List[str]] (responses per problem)
        - Round 1+ mutation outputs: vLLM outputs with metadata

        Args:
            problems: List of problem dicts
            responses_or_outputs: Either List[List[str]] or vLLM outputs
            metadata: Metadata list for mutation outputs (prob_idx, target)
            source: Source label ("elicit" or "mutation")

        Returns:
            Total number of candidates added
        """
        from collections import defaultdict

        # Normalize input to grouped format: prob_idx -> [(raw_text, target), ...]
        grouped = defaultdict(list)

        if metadata is not None:
            # Mutation outputs with metadata
            for output, meta in zip(responses_or_outputs, metadata):
                prob_idx = meta['prob_idx']
                target = meta.get('target', 'GENERAL')
                for out in output.outputs:
                    grouped[prob_idx].append((out.text, target))
        else:
            # Elicit responses: List[List[str]]
            for prob_idx, resps in enumerate(responses_or_outputs):
                for resp in resps:
                    grouped[prob_idx].append((resp, "ELICIT"))

        if not grouped:
            return 0

        # Execute per problem
        total_added = 0
        for prob_idx, items in grouped.items():
            problem = problems[prob_idx]
            pool = problem['pool']
            db_path = problem.get('db_path')

            # Extract raw texts for parallel execution
            raw_texts = [item[0] for item in items]

            # Execute in parallel
            if db_path:
                exec_infos = self.execute_parallel(raw_texts, db_path, timeout=self.exec_timeout)
            else:
                exec_infos = [{'sql': self.extract_sql(resp)} for resp in raw_texts]

            # Add to pool with skeleton
            for (raw_text, target), exec_info in zip(items, exec_infos):
                sql = exec_info.get('sql', '')
                skeleton = extract_skeleton(sql)
                cand = {
                    'sql': sql,
                    'raw_response': raw_text,
                    'skeleton': skeleton,
                    'exec_info': exec_info,
                    'mutation_target': target,
                    'source': source,
                }
                if pool.add(cand):
                    total_added += 1

        return total_added

    # ==========================================================================
    # OPERATOR 2: ScoreAndTarget - Combined scoring + target selection
    # ==========================================================================

    def _score_and_select_targets(self, problems: List[Dict]) -> int:
        """
        Unified ScoreAndTarget Operator: Score candidates AND select mutation targets.

        One vLLM call per candidate that:
        1. Assigns confidence score (1-10)
        2. Selects mutation target for next round

        Only processes unscored valid candidates.

        Args:
            problems: List of problem dicts

        Returns:
            Total number of candidates scored
        """
        from vllm import SamplingParams

        # Collect all unscored valid candidates
        all_prompts = []
        prompt_to_idx = []  # (prob_idx, cand_idx_in_unscored_list)

        unscored_lists = []
        for prob_idx, problem in enumerate(problems):
            unscored = problem['pool'].get_unscored_valid()
            unscored_lists.append(unscored)

            for cand_idx, cand in enumerate(unscored):
                sql = cand.get('sql', '')
                exec_status = self.get_status_string(cand.get('exec_info', {}))
                prompt = build_score_and_target_prompt(
                    question=problem['orig_prompt'],
                    sql=sql,
                    exec_status=exec_status
                )
                all_prompts.append(self.render_prompt(prompt))
                prompt_to_idx.append((prob_idx, cand_idx))

        total_unscored = len(all_prompts)
        if total_unscored == 0:
            print(f"         No unscored candidates to process")
            return 0

        print(f"         Scoring {total_unscored} valid candidates...")

        # Single batch vLLM call using critic model
        sampling_params = SamplingParams(
            n=1,
            temperature=self.verifier_temperature,
            max_tokens=self.verifier_max_tokens
        )
        # Use critic_llm for scoring (may be same as llm or different)
        outputs = self.critic_llm.generate(all_prompts, sampling_params)

        # Parse and assign scores + targets
        for output, (prob_idx, cand_idx) in zip(outputs, prompt_to_idx):
            response = output.outputs[0].text
            parsed = parse_score_and_target(response)

            cand = unscored_lists[prob_idx][cand_idx]

            # If parsing failed (target is None), set confidence to 0
            # This ensures PARSE_FAILED candidates don't pollute greedy selection
            if parsed['target'] is None:
                cand['confidence'] = 0
                cand['verifier_scores'] = {
                    'syntax': 0, 'schema': 0, 'logic': 0, 'completeness': 0,
                    'confidence': 0, 'parse_failed': True,
                }
            else:
                cand['confidence'] = parsed['confidence']
                cand['verifier_scores'] = {
                    'syntax': parsed['syntax'],
                    'schema': parsed['schema'],
                    'logic': parsed['logic'],
                    'completeness': parsed['completeness'],
                    'confidence': parsed['confidence'],
                }

            cand['next_target'] = parsed['target']
            cand['issues'] = parsed['issues']
            # Save raw verifier response for debugging
            cand['verifier_raw_response'] = response

        # Update pools with scores
        for problem, scored in zip(problems, unscored_lists):
            problem['pool'].update_scores(scored)

        # Count invalid candidates by category (these weren't sent to verifier)
        exec_error_count = 0  # syntax_valid=False (syntax error, runtime error)
        empty_result_count = 0  # syntax_valid=True, has_result=False (empty result)
        timeout_count = 0  # timeout=True

        for problem in problems:
            for cand in problem['pool'].get_invalid():
                exec_info = cand.get('exec_info', {})
                if exec_info.get('timeout', False):
                    timeout_count += 1
                elif exec_info.get('syntax_valid', False) and not exec_info.get('has_result', False):
                    empty_result_count += 1
                else:
                    exec_error_count += 1

        # Log target distribution and confidence stats for scored candidates
        target_counts = {}
        confidence_stats = {'scores': []}

        for scored_list in unscored_lists:
            for cand in scored_list:
                target = cand.get('next_target')  # Can be None now
                if target is None:
                    target = 'PARSE_FAILED'
                target_counts[target] = target_counts.get(target, 0) + 1

                # Track confidence for successfully parsed
                if target != 'PARSE_FAILED':
                    confidence_stats['scores'].append(cand.get('confidence', 0))

        # Separate into categories:
        # 1. Actionable mutation targets (e.g., SELECT, WHERE, JOIN)
        # 2. NONE - model says SQL is correct (has valid confidence)
        # 3. Errors - split into 4 types, all get conf=0
        parse_failed_count = target_counts.pop('PARSE_FAILED', 0)
        none_count = target_counts.pop('NONE', 0)

        # Log actionable mutation targets
        if target_counts:
            target_dist = ", ".join(f"{k}:{v}" for k, v in sorted(target_counts.items()))
            print(f"         Mutation targets: {target_dist}")
        else:
            print(f"         Mutation targets: (none)")

        # Log model-selected NONE (these have valid confidence scores)
        if none_count > 0:
            print(f"         Model says OK:    NONE:{none_count} (model thinks SQL is correct)")

        # Log error cases separately (all get conf=0)
        # 4 categories: EXEC_ERROR (syntax/runtime), EMPTY_RESULT, TIMEOUT, PARSE_FAILED
        print(f"         Errors (conf=0):  EXEC_ERROR:{exec_error_count}, EMPTY_RESULT:{empty_result_count}, TIMEOUT:{timeout_count}, PARSE_FAILED:{parse_failed_count}")

        # Log confidence distribution for valid scores (NONE + mutation targets)
        if confidence_stats['scores']:
            scores = confidence_stats['scores']
            avg_conf = sum(scores) / len(scores)
            high_conf = sum(1 for s in scores if s >= 8)
            low_conf = sum(1 for s in scores if s < 5)
            print(f"         Confidence stats: avg={avg_conf:.1f}, high(>=8):{high_conf}, low(<5):{low_conf}")

        return total_unscored

    # ==========================================================================
    # Main iteration logic
    # ==========================================================================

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

        Flow:
        - Round 0: Elicit → Execute → ScoreAndTarget
        - Round 1+: Mutate (using targets from previous round) → Execute → ScoreAndTarget

        vLLM calls per round:
        - Round 0: generate + [over-gen] + score_and_target = 2-3 calls
        - Round 1+: mutation + [over-gen] + score_and_target = 2-3 calls
        """
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)

        # Initialize debugger on first iteration if debug is enabled
        if self.debug and self.debugger is None:
            try:
                from debug.on_the_fly import OnTheFlyDebugger, create_eval_func
                eval_func = create_eval_func(timeout=int(self.exec_timeout))
                self.debugger = OnTheFlyDebugger(
                    log_dir=self.debug_log_dir,
                    confidence_threshold=8.0,
                    enabled=True,
                    eval_func=eval_func,
                    config={},  # Empty config = write debug.jsonl directly to log_dir (shard output dir)
                )
            except ImportError as e:
                print(f"[Warning] Could not initialize debugger: {e}")
                self.debug = False

        # Use first_round_temperature for round 0
        round_temp = self.first_round_temperature if (iteration == 0 and self.first_round_temperature) else temperature

        # Initialize pools if not present
        for problem in problems:
            if 'pool' not in problem:
                problem['pool'] = CandidatePool()

        if iteration == 0:
            # ===== Round 0: Initial generation =====
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}/{T-1}")
            print(f"{'='*60}")
            print(f"\n=== Round 0: Elicit (temp={round_temp}) ===")
            print(f"Flow: Generate → Execute → ScoreAndTarget")

            prompts = [self.build_prompt(p, 0) for p in problems]

            # Step 1: Generate K candidates
            print(f"\n[vLLM #1] Generate: Elicit {K} candidates per problem...")
            responses = self.generate_candidates(prompts, K, round_temp, max_tokens)

            # Step 2: Execute and add to pool (unified operator)
            print(f"[CPU] Execute: Running SQL and adding to pool...")
            n_added = self._execute_to_pool(problems, responses, source="elicit")
            print(f"         Added {n_added} candidates to pools")

            # Step 3: Over-gen if needed
            if self.rollout_multiplier > 1:
                overgen_indices = [i for i, p in enumerate(problems) if p['pool'].valid_size <= K // 2]
                if overgen_indices:
                    extra_K = (self.rollout_multiplier - 1) * K
                    overgen_prompts = [prompts[i] for i in overgen_indices]
                    print(f"\n[vLLM #2] Over-gen: {len(overgen_indices)} problems with valid_size <= {K//2}")
                    print(f"         Generating {extra_K} more candidates each...")
                    extra_responses = self.generate_candidates(overgen_prompts, extra_K, round_temp, max_tokens)

                    # Map back to original problem indices
                    extra_responses_full = [[] for _ in problems]
                    for i, resp in zip(overgen_indices, extra_responses):
                        extra_responses_full[i] = resp

                    print(f"[CPU] Execute: Running SQL for over-gen candidates...")
                    n_extra = self._execute_to_pool(problems, extra_responses_full, source="overgen")
                    print(f"         Added {n_extra} over-gen candidates")
                else:
                    print(f"\n[Skip] Over-gen: All problems have valid_size > {K//2}")

            # Step 4: Score and select targets (unified operator)
            if self.use_verifier:
                vllm_num = '3' if self.rollout_multiplier > 1 else '2'
                print(f"\n[vLLM #{vllm_num}] ScoreAndTarget: Combined scoring + target selection...")
                self._score_and_select_targets(problems)

                # Debug: check for high-confidence wrong predictions
                if self.debugger:
                    self.debugger.check_candidates(problems, iteration=0, phase="elicit")
            else:
                print(f"\n[Skip] ScoreAndTarget: use_verifier=False")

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
            # ===== Round 1+: Mutation using targets from previous round =====
            num_groups = K // M
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}/{T-1}")
            print(f"{'='*60}")
            print(f"\n=== Round {iteration}: Mutation ({num_groups} groups × {M} outputs) ===")
            print(f"Flow: Mutate → Execute → ScoreAndTarget")

            # Step 1: Build mutation prompts using targets from previous scoring
            mutation_prompts = []
            mutation_metadata = []
            target_counts = {}
            n_skipped_consistent = 0
            n_skipped_empty = 0
            n_none = 0
            n_no_target = 0

            for prob_idx, problem in enumerate(problems):
                if self.skip_mutation_if_consistent and problem.get('is_consistent', False):
                    n_skipped_consistent += 1
                    continue

                pool = problem['pool']
                if pool.size == 0:
                    n_skipped_empty += 1
                    continue

                # Get top num_groups candidates by confidence
                base_candidates = pool.get_top_k(num_groups)

                for group_idx, base_cand in enumerate(base_candidates):
                    # Use target from previous scoring
                    target = base_cand.get('next_target')

                    # Skip if no valid target (parse failed)
                    if target is None:
                        n_no_target += 1
                        continue

                    if target == "NONE" and not self.force_mutation:
                        n_none += 1
                        continue
                    if target == "NONE":
                        # force_mutation is True, but NONE means "good enough"
                        # skip anyway since we don't have a specific target
                        n_none += 1
                        continue

                    target_counts[target] = target_counts.get(target, 0) + 1
                    prompt = self.build_prompt(
                        problem, iteration,
                        base_candidate=base_cand,
                        mutation_target=target
                    )
                    mutation_prompts.append(prompt)
                    mutation_metadata.append({
                        'prob_idx': prob_idx,
                        'base_cand': base_cand,
                        'target': target,
                    })

            if n_skipped_consistent > 0 or n_skipped_empty > 0 or n_no_target > 0:
                print(f"         Skipped: {n_skipped_consistent} consistent, {n_skipped_empty} empty, {n_no_target} no_target")

            # Log target distribution
            target_dist = ", ".join(f"{k}:{v}" for k, v in sorted(target_counts.items()))
            skip_info = []
            if n_none > 0:
                skip_info.append(f"NONE:{n_none}")
            if n_no_target > 0:
                skip_info.append(f"NO_TARGET:{n_no_target}")
            skip_str = ", ".join(skip_info)
            print(f"         Targets: {target_dist}" + (f" (skipped: {skip_str})" if skip_str else ""))

            if not mutation_prompts:
                print("[Skip] No candidates to mutate")
                return problems

            # Step 2: Generate mutations
            print(f"\n[vLLM #1] Mutation: Generating {len(mutation_prompts)} × {M} = {len(mutation_prompts)*M} candidates...")
            from vllm import SamplingParams
            mutation_params = SamplingParams(n=M, temperature=temperature, max_tokens=max_tokens)
            mutation_outputs = self.llm.generate(mutation_prompts, mutation_params)

            # Step 3: Execute and add to pool (unified operator)
            print(f"[CPU] Execute: Running SQL and adding mutations to pool...")
            n_mutations = self._execute_to_pool(problems, mutation_outputs, mutation_metadata, source="mutation")
            print(f"         Added {n_mutations} mutation candidates")

            # Step 4: Over-gen if needed
            if self.rollout_multiplier > 1:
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
                    print(f"\n[vLLM #2] Over-gen: {len(overgen_prompts)} problems with valid_size <= {K//2}")
                    print(f"         Generating {extra_K} more candidates each...")
                    extra_params = SamplingParams(n=extra_K, temperature=temperature, max_tokens=max_tokens)
                    extra_outputs = self.llm.generate(overgen_prompts, extra_params)
                    print(f"[CPU] Execute: Running SQL for over-gen candidates...")
                    n_extra = self._execute_to_pool(problems, extra_outputs, overgen_metadata, source="overgen")
                    print(f"         Added {n_extra} over-gen candidates")
                else:
                    print(f"\n[Skip] Over-gen: All problems have valid_size > {K//2}")

            # Step 5: Score and select targets (unified operator)
            if self.use_verifier:
                vllm_num = '3' if self.rollout_multiplier > 1 else '2'
                print(f"\n[vLLM #{vllm_num}] ScoreAndTarget: Combined scoring + target selection...")
                self._score_and_select_targets(problems)

                # Debug: check for high-confidence wrong predictions
                if self.debugger:
                    self.debugger.check_candidates(problems, iteration=iteration, phase="mutation")
            else:
                print(f"\n[Skip] ScoreAndTarget: use_verifier=False")

            # Step 6: Update top_k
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

                # Print debug summary at the end
                if self.debugger:
                    self.debugger.print_summary()

        return problems

    def _finalize_top_k(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        iteration: int
    ):
        """
        Final round: Select top-K from ALL history for final output.
        """
        print(f"\n=== Final Round (iteration {iteration}) - Selecting top-K from pool ===")

        for prob_idx, problem in enumerate(problems):
            pool = problem['pool']
            top_k = pool.get_top_k_valid(K)
            problem['top_k_candidates'] = top_k
            problem['selected_candidates'] = self.select_candidates(top_k, M)

            # Log scoring summary
            print(f"\n[Problem {prob_idx}] Top-{K} candidates by confidence:")
            for rank, cand in enumerate(top_k[:5], 1):  # Show top 5
                conf = cand.get('confidence', 0)
                scores = cand.get('verifier_scores', {})
                target = cand.get('mutation_target', 'ELICIT')
                next_target = cand.get('next_target', '-')
                sql_preview = cand.get('sql', '')[:60].replace('\n', ' ')
                print(f"  #{rank}: conf={conf}, target={target}, next={next_target}")
                print(f"       SQL: {sql_preview}...")

        print(f"\n{'='*60}")
        print(f"Final Summary: {len(problems)} problems, each with top-{K} candidates")
        print(f"{'='*60}")

    def get_final_candidates(self, problem: Dict) -> List[Any]:
        """
        Get final candidates for export from the pool.

        Override base class to use pool-based storage.

        Args:
            problem: Problem dict with 'pool' or 'top_k_candidates'

        Returns:
            List of final candidates
        """
        # First check for top_k_candidates (set by final_round)
        if 'top_k_candidates' in problem:
            return problem['top_k_candidates']

        # Fallback to pool
        if 'pool' in problem:
            pool = problem['pool']
            return pool.get_top_k_valid(16)  # Default to top 16

        # Last fallback to base class behavior
        return super().get_final_candidates(problem)

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print skeleton-specific configuration."""
        print(f"\n{'='*60}")
        print(f"Skeleton-Based Self-Evolve Configuration (Refactored):")
        print(f"  Model: {self.model_name}")
        print(f"  K (candidates per iteration): {K}")
        print(f"  M (selected for next): {M}")
        print(f"  T (total iterations): {T}")
        print(f"  Temperature: {temperature}")
        if self.first_round_temperature is not None:
            print(f"  First round temperature: {self.first_round_temperature}")
        print(f"  Use LLM skeleton: {self.use_llm_skeleton}")
        print(f"  Use verifier: {self.use_verifier}")
        print(f"  Verifier max_tokens: {self.verifier_max_tokens}")
        print(f"  Skip mutation if consistent: {self.skip_mutation_if_consistent}")
        print(f"  Consistency threshold: {self.consistency_threshold}")
        print(f"  Force mutation: {self.force_mutation}")
        print(f"  Rollout multiplier: {self.rollout_multiplier}")
        print(f"  Debug mode: {self.debug}")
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
    # Mutation strategy
    force_mutation: bool = False,
    # Over-sampling strategy
    rollout_multiplier: int = 1,
    # Debug mode
    debug: bool = False,
    debug_log_dir: str = 'logs/debug',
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
        force_mutation: Force mutation even when LLM selects NONE
        rollout_multiplier: Over-generate N*K candidates when valid <= K//2 (default 1 = no over-sampling)
        debug: Enable on-the-fly debug detection
        debug_log_dir: Directory for debug logs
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
        force_mutation=force_mutation,
        rollout_multiplier=rollout_multiplier,
        debug=debug,
        debug_log_dir=debug_log_dir,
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
