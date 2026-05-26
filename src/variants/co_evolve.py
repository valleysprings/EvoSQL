"""
Co-Evolve (Critic-Guided Evolution).

Unified evolution approach with LLM-based scoring and target-directed mutation.
The experience/router/auxiliary-SQL branch is disabled.

Key Architecture:
- Two unified operators:
  1. Execute: Generate → SQL extraction → Execute → Add to pool
  2. Critic: LLM scoring + mutation target selection (one vLLM call)

Flow (base co-evolve):
- Round 0: Elicit → Execute → Critic
- Round 1+: Mutate (using targets from previous round) → Execute → Critic

Disabled flow (use_experience=True):
- Round 0: Router (pre-eval) -> Generate (solutions + auxiliary) -> Execute -> Critic -> Score experience -> Decide
- Round 1+: Generate (mutations + auxiliary per strategy) -> Execute -> Critic -> Score experience -> Decide
"""

import os
import sys
import random
from typing import List, Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from prompt.generator import (
    build_aggregated_mutation_prompt,
    build_cluster_aggregation_prompt,
    build_elicit_prompt,
)
from base import critic, generator
# Experience router is disabled; do not import or run critic_router/critic_experience.
# from base.router import critic_router, critic_experience
from memory.pool import Pool
from memory.selection import sample_top_k_candidates, softmax_sampling, softmax_sampling_clusters
from base.code_exec import execute_to_pool, get_problem_log_idx
from base.early_stop import EarlyStopPolicy
from utils.parser.llm import extract_sql_from_response
from utils.parser.args import load_yaml_config, require_config_int


def _truncate_config_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or not text or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n... [truncated]"


class CoEvolve:
    """
    Critic-guided Co-Evolve with LLM teacher scoring.

    The use_experience=True branch is disabled:
    - Router-based difficulty assessment and strategy routing
    - Auxiliary SQL generation for experience accumulation
    - Experience scoring and distribution across rounds
    """

    def __init__(
        self,
        args,
        logger,
        time_logger,
        limit_prefix: str = "",
        model_tag: str = "",
        method_tag: str = "co-evolve",
    ):
        """
        Initialize CoEvolve from args object.

        Args:
            args: Parsed command-line arguments
            logger: Progress logger
            time_logger: Time logger
            limit_prefix: Prefix for limit (e.g., "limit10")
            model_tag: Model tag for logging
            method_tag: Method tag (default "co-evolve")
        """
        # Model
        self.model_name = args.model
        self.tp_size = args.tp_size
        self.dtype = args.dtype
        self.seed = args.seed

        # Verifier settings
        self.use_verifier = args.use_verifier
        self.verifier_temperature = args.verifier_temperature
        self.verifier_max_tokens = args.verifier_max_tokens

        # Consistency check
        self.consistency_threshold = getattr(args, 'consistency_threshold', 0.8)
        self.valid_ratio_threshold = getattr(args, 'valid_ratio_threshold', 0.5)
        self.min_rounds = getattr(args, 'min_rounds', 0)
        self.skip_evolve_if_consistent = getattr(args, 'skip_evolve_if_consistent', False)

        # Evolution strategy
        self.force_evolve = args.force_evolve
        self.none_supplement_ratio = args.none_supplement_ratio
        self.max_candidates_per_target = args.max_candidates_per_target
        self.use_group_critic = getattr(args, 'use_group_critic', False)
        self.group_critic_prompt = args.group_critic_prompt
        self.critic_output_checklist = getattr(args, 'critic_output_checklist', False)
        self.use_cluster_mode = getattr(args, 'use_cluster_mode', True)
        self.cluster_no_score = getattr(args, 'cluster_no_score', False)
        self.evolve_config = load_yaml_config(getattr(args, 'config', None))
        self.cluster_critic_max_tokens = require_config_int(
            self.evolve_config,
            'cluster_critic',
            'max_tokens',
            env_name='TTS2_CLUSTER_CRITIC_MAX_TOKENS',
        )
        self.cluster_aggregation_max_sql_variants = require_config_int(
            self.evolve_config,
            'cluster_aggregation',
            'max_sql_variants',
            env_name='TTS2_CLUSTER_AGG_MAX_SQL_VARIANTS',
        )
        self.cluster_aggregation_max_schema_chars = require_config_int(
            self.evolve_config,
            'cluster_aggregation',
            'max_schema_chars',
            env_name='TTS2_CLUSTER_AGG_MAX_SCHEMA_CHARS',
        )
        self.cluster_aggregation_max_tokens = require_config_int(
            self.evolve_config,
            'cluster_aggregation',
            'max_tokens',
            env_name='TTS2_CLUSTER_AGG_MAX_TOKENS',
        )
        self.experience_router_max_tokens = require_config_int(
            self.evolve_config,
            'experience',
            'router_max_tokens',
            env_name='TTS2_EXPERIENCE_ROUTER_MAX_TOKENS',
        )

        # Score computation
        self.gamma = args.gamma
        self.consistency_weight = args.consistency_weight
        self.tau = args.tau
        self.early_stop_tau = getattr(args, 'early_stop_tau', self.tau)
        self.min_active_ratio = args.min_active_ratio
        self.topk_tiebreak = getattr(args, 'topk_tiebreak', 'newer')
        self.new_candidate_utility_margin = float(getattr(args, 'new_candidate_utility_margin', 0.0) or 0.0)
        self.consistency_bonus_cap = getattr(args, 'consistency_bonus_cap', None)
        self.consistency_bonus_require_tau_recipient = bool(
            getattr(args, 'consistency_bonus_require_tau_recipient', False)
        )
        self.pairwise_reward_enabled = getattr(args, 'pairwise_reward', False)
        from config import load_config as load_llm_config
        llm_critic_config = (load_llm_config().get('critic', {}) or {})
        pairwise_reward_llm_config = llm_critic_config.get('pairwise_reward')
        if self.pairwise_reward_enabled:
            assert isinstance(pairwise_reward_llm_config, dict), (
                "Missing llm_config.yaml field: critic.pairwise_reward"
            )
            for key in (
                'model_path',
                'dtype',
                'tp_size',
                'generator_gpu_memory_utilization',
                'gpu_memory_utilization',
                'temperature',
                'max_tokens',
            ):
                assert key in pairwise_reward_llm_config, (
                    f"Missing llm_config.yaml field: critic.pairwise_reward.{key}"
                )
            self.pairwise_reward_model = pairwise_reward_llm_config['model_path']
            self.pairwise_reward_dtype = pairwise_reward_llm_config['dtype']
            self.pairwise_reward_add_consistency_bonus = args.pairwise_reward_add_consistency_bonus
            self.pairwise_reward_consistency_weight = args.pairwise_reward_consistency_weight
            self.pairwise_reward_temperature = float(pairwise_reward_llm_config['temperature'])
            self.pairwise_reward_max_tokens = int(pairwise_reward_llm_config['max_tokens'])
            self.pairwise_reward_tp_size = int(pairwise_reward_llm_config['tp_size'])
            self.pairwise_reward_generator_gpu_memory_utilization = float(
                pairwise_reward_llm_config['generator_gpu_memory_utilization']
            )
            self.pairwise_reward_gpu_memory_utilization = float(pairwise_reward_llm_config['gpu_memory_utilization'])
        else:
            self.pairwise_reward_model = None
            self.pairwise_reward_dtype = None
            self.pairwise_reward_add_consistency_bonus = False
            self.pairwise_reward_consistency_weight = 0.0
            self.pairwise_reward_temperature = None
            self.pairwise_reward_max_tokens = None
            self.pairwise_reward_tp_size = 1
            self.pairwise_reward_generator_gpu_memory_utilization = None
            self.pairwise_reward_gpu_memory_utilization = None
        self.pairwise_reward_llm = None

        # Dual model support. Pairwise reward uses a separate reward model,
        # so enabling it forces dual-model loading even when
        # --critic-model is not provided.
        requested_critic_model = getattr(args, 'critic_model', None)
        self.critic_model_name = (
            self.pairwise_reward_model
            if self.pairwise_reward_enabled
            else requested_critic_model
        )
        self.critic_tp_size = self.pairwise_reward_tp_size if self.pairwise_reward_enabled else 1
        self.use_dual_model = self.pairwise_reward_enabled or (
            self.critic_model_name is not None
            and self.critic_model_name != self.model_name
        )
        self.critic_llm = None

        # Selection (softmax sampling)
        self.use_linear_decay = args.use_linear_decay
        self.temperature_start = args.temperature_start
        self.temperature_end = args.temperature_end
        self.temperature_default = args.temperature_default
        self.score_offset = args.score_offset

        # Experience mode is temporarily disabled while aggregation semantics are
        # being simplified around payload-level selection instead of group-level routing.
        self.use_experience_requested = getattr(args, 'use_experience', False)
        self.use_experience = False
        self.experience_top_k = getattr(args, 'experience_top_k', 3)
        self.training = getattr(args, 'training', False)
        self.use_gold_answer_for_teacher = getattr(args, 'use_gold_answer_for_teacher', False)

        # Verification SQL
        self.use_verification = getattr(args, 'use_verification', False)
        self.verification_top_k = getattr(args, 'verification_top_k', 3)
        self.verification_temperature = getattr(args, 'verification_temperature', 0.6)

        # Logging
        self.logger = logger
        self.time_logger = time_logger
        if self.use_experience_requested:
            self.logger.warning(
                "Experience mode is temporarily disabled; falling back to standard co-evolve."
            )

        # Execution
        self.num_workers = args.num_workers
        self.sql_timeout = args.sql_timeout

        # Output / metadata
        self.verbose = args.verbose
        self.eval_base = "eval_tmp"
        self.limit_prefix = limit_prefix
        self.method_tag = method_tag
        self.dataset = args.dataset
        self.model_tag = model_tag
        self.variant = model_tag
        self.log_suffix = getattr(args, 'log_suffix', '')

        # Debug
        self.debug = args.debug
        self.debug_config = {}
        self.m_suffix = ""  # Will be set by grid_eval for multi-M experiments

        # Early stop policy
        self.early_stop_policy = EarlyStopPolicy(
            consistency_ratio=self.consistency_threshold,
            valid_ratio_threshold=self.valid_ratio_threshold,
            tau=self.early_stop_tau,
            min_rounds=self.min_rounds,
            global_active_ratio=self.min_active_ratio,
        )

    def _select_final_candidates(self, pool: Pool, K: int, M: int, iteration: int):
        """Select final pi* samples from the top-k utility-ranked valid candidates."""
        top_k = pool.get_top_k(K, t=iteration, valid_only=True)
        selected = sample_top_k_candidates(
            top_k,
            top_k=K,
            M=M,
            seed=self.seed + iteration,
            temperature=self.temperature_default,
            score_offset=self.score_offset,
        )
        return top_k, selected

    def setup(self):
        """Initialize model(s) and tokenizer(s)."""
        from config import create_llm, get_backend

        self.tokenizer = None
        self.backend = get_backend()

        if self.backend != "openai":
            from transformers import AutoTokenizer

            tokenizer_kwargs = {
                "trust_remote_code": True,
                "local_files_only": True,
            }
            model_name_lower = self.model_name.lower()
            if "mistral" in model_name_lower or "ministral" in model_name_lower:
                tokenizer_kwargs["fix_mistral_regex"] = True

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                **tokenizer_kwargs,
            )

        # Log directory for all debug loggers
        if self.method_tag == "single_turn":
            base_log_dir = os.path.join('logs', 'single_turn', self.limit_prefix, self.dataset, self.model_tag)
            exec_log_dir = os.path.join(base_log_dir, 'execution') if self.debug else None
            llm_log_dir = os.path.join(base_log_dir, 'llm') if self.debug else None
        else:
            # Multi-turn logs are M-scoped and are assigned by grid_eval before each run.
            base_log_dir = None
            exec_log_dir = None
            llm_log_dir = None
        if base_log_dir and self.log_suffix:
            base_log_dir = os.path.join(base_log_dir, self.log_suffix)
            exec_log_dir = os.path.join(base_log_dir, 'execution') if self.debug else None
            llm_log_dir = os.path.join(base_log_dir, 'llm') if self.debug else None

        from utils.logger.execution import ExecutionLogger
        self.critic_logger = ExecutionLogger(
            log_dir=exec_log_dir,
            enabled=self.debug,
            model_tag=self.model_tag,
        )

        from utils.logger.llm import LLMLogger
        self.llm_logger = LLMLogger(
            log_dir=llm_log_dir,
            model_tag=self.model_tag,
            enabled=self.debug,
            tokenizer=getattr(self, 'tokenizer', None),
        )

        self.logger.info(f"Loading {self.backend} generator model: {self.model_name}")
        try:
            import torch
            n_gpus = torch.cuda.device_count()
        except ImportError:
            n_gpus = 0
        self.logger.info(f"Detected {n_gpus} GPUs")

        if self.use_dual_model:
            self.llm = create_llm(
                model_name=self.model_name,
                tp_size=self.tp_size,
                dtype=self.dtype,
                seed=self.seed,
                gpu_memory_utilization=(
                    self.pairwise_reward_generator_gpu_memory_utilization
                    if self.pairwise_reward_enabled
                    else 0.45
                ),
            )
            self.logger.info(f"Loading critic model: {self.critic_model_name}")
            self.critic_llm = create_llm(
                model_name=self.critic_model_name,
                tp_size=self.critic_tp_size,
                dtype=self.pairwise_reward_dtype if self.pairwise_reward_enabled else self.dtype,
                seed=self.seed,
                gpu_memory_utilization=self.pairwise_reward_gpu_memory_utilization if self.pairwise_reward_enabled else 0.45,
            )
            if self.pairwise_reward_enabled:
                self.pairwise_reward_llm = self.critic_llm
        else:
            self.llm = create_llm(
                model_name=self.model_name,
                tp_size=self.tp_size,
                dtype=self.dtype,
                seed=self.seed,
            )
            self.critic_llm = self.llm

        if self.pairwise_reward_enabled and self.pairwise_reward_llm is None:
            self.logger.info(f"Loading reward model: {self.pairwise_reward_model}")
            self.pairwise_reward_llm = create_llm(
                model_name=self.pairwise_reward_model,
                tp_size=self.pairwise_reward_tp_size,
                dtype=self.pairwise_reward_dtype,
                seed=self.seed,
                gpu_memory_utilization=self.pairwise_reward_gpu_memory_utilization,
            )

        # Create render_prompt function
        from base.llm_exec import render_prompt as _render_prompt
        self.render_prompt = lambda p, phase="aggregate": _render_prompt(p, phase)

    def select_candidates(self, candidates: List[Dict], M: int, **kwargs) -> List[List[Dict]]:
        """
        Select candidates using softmax sampling over utility scores (Eq. 10).

        Returns:
            List of groups, each containing M selected candidates
        """
        for key in ('num_groups', 'iteration', 'T', 'seed'):
            assert key in kwargs and kwargs[key] is not None, (
                f"Missing required select_candidates argument: {key}"
            )
        num_groups = kwargs['num_groups']
        iteration = kwargs['iteration']
        T = kwargs['T']
        seed = kwargs['seed']

        # Cluster mode: sample M unique clusters (not groups)
        if self.use_cluster_mode:
            total_M = num_groups * M
            selected = softmax_sampling_clusters(
                candidates,
                M=total_M,
                iteration=iteration,
                T=T,
                seed=seed,
                use_linear_decay=self.use_linear_decay,
                temperature_start=self.temperature_start,
                temperature_end=self.temperature_end,
                temperature_default=self.temperature_default,
                score_offset=self.score_offset,
            )
            # Split into groups for compatibility
            groups = []
            for i in range(0, len(selected), M):
                groups.append(selected[i:i+M])
            return groups

        # Standard mode: sample groups with possible repetition
        groups = softmax_sampling(
            candidates,
            num_groups=num_groups,
            M=M,
            iteration=iteration,
            T=T,
            seed=seed,
            use_linear_decay=self.use_linear_decay,
            temperature_start=self.temperature_start,
            temperature_end=self.temperature_end,
            temperature_default=self.temperature_default,
            score_offset=self.score_offset,
        )

        return groups

    # =========================================================================
    # Experience Mode Methods (only active when use_experience=True)
    # =========================================================================

    def _execute_and_store_auxiliary(
        self,
        problem,
        prob_idx: int,
        aux_sqls: List[Dict],
        iteration: int,
    ):
        """Execute auxiliary SQLs and store results in experience pool."""
        from utils.eval.sql_execution import execute_sql_check

        db_path = problem.db_path
        if not db_path or not aux_sqls:
            return

        pool = problem.pool
        for aux in aux_sqls:
            sql = aux.get('sql', '')
            if not sql:
                continue

            try:
                exec_result = execute_sql_check(
                    db_path=db_path,
                    sql=sql,
                    timeout=10,
                    problem_idx=get_problem_log_idx(problem, prob_idx),
                    db_id=problem.db_id,
                    iteration=iteration,
                    source='auxiliary',
                )
                exp = {
                    'purpose': aux.get('purpose', 'check'),
                    'description': aux.get('description', ''),
                    'sql': sql,
                    'result': exec_result.get('result', []),
                    'error': exec_result.get('error_msg', None),
                }
            except Exception as e:
                exp = {
                    'purpose': aux.get('purpose', 'check'),
                    'description': aux.get('description', ''),
                    'sql': sql,
                    'result': None,
                    'error': str(e),
                }

            pool.add_experience(exp, iteration, deduplicate=True)

    def run_iteration(
        self,
        problems,
        K: int,
        M: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
        **kwargs
    ):
        """Run single evolution iteration (handles both lineage and experience modes)."""
        for key in ('T', 'seed'):
            assert key in kwargs and kwargs[key] is not None, (
                f"Missing required run_iteration argument: {key}"
            )
        T = kwargs['T']
        seed = kwargs['seed'] + iteration
        random.seed(seed)
        num_payloads = K

        # Initialize pools
        for problem in problems:
            if problem.pool is None:
                problem.pool = Pool()
            problem.pool.topk_tiebreak = self.topk_tiebreak
            problem.pool.new_candidate_utility_margin = self.new_candidate_utility_margin
            if self.use_experience and problem._next_round_strategy is None:
                pass  # Already None by default

        # Reset execution logger for this iteration
        if self.debug:
            self.critic_logger.reset(suffix=f"{self.m_suffix}_round{iteration}")
            self.llm_logger.reset(suffix=self.m_suffix)

        n_stopped = sum(1 for p in problems if p.early_stop)
        if n_stopped > 0 and iteration > 0:
            self.logger.info(f"[Early Stop] {n_stopped}/{len(problems)} already stopped")

        self.logger.section(f"Iteration {iteration}/{T-1}")

        # ===== Generator Phase =====
        if iteration == 0:
            self.logger.info(f"=== Round 0: Elicit ===")

            # Pre-evaluate for experience mode
            if self.use_experience:
                max_auxiliary = min(2, num_payloads // 2) if num_payloads > 1 else 0
                strategies = critic_router(
                    problems=problems, num_groups=num_payloads, max_auxiliary=max_auxiliary,
                    render_prompt_fn=self.render_prompt, critic_llm=self.critic_llm,
                    temperature=self.verifier_temperature, iteration=None, logger=self.logger,
                )

            # Generate solutions
            for prob_idx, problem in enumerate(problems):
                if self.use_experience:
                    strategy = strategies.get(prob_idx, {})
                    aux_group_indices = strategy.get('auxiliary_groups', [])
                    aux_types = strategy.get('auxiliary_types', {})
                    suggestions = strategy.get('suggestions', [])
                    n_aux_groups = len(aux_group_indices)
                    n_sol_groups = num_payloads - n_aux_groups
                    n_solutions = n_sol_groups

                    if n_solutions > 0:
                        from base.llm_exec import execute_with_generation_config
                        schema = problem.schema
                        question = problem.question
                        hint = problem.hint
                        prompt_text = build_elicit_prompt(
                            schema=schema,
                            question=question,
                            hint=hint,
                        )
                        prompt = self.render_prompt(prompt_text, phase="elicit")
                        outputs = execute_with_generation_config(
                            self.llm, [prompt], n=n_solutions, temperature=temperature, max_tokens=max_tokens,
                            time_logger=self.time_logger, phase='llm_elicit',
                            extra_metadata={'n_solutions': n_solutions, 'iteration': iteration, 'stage': 'elicit'},
                            llm_logger=self.llm_logger, llm_phase="elicit", iteration=iteration,
                            problem_indices=[get_problem_log_idx(problem, prob_idx)],
                        )
                        execute_to_pool(
                            problems=[problem],
                            responses_or_outputs=outputs,
                            metadata=[{'prob_idx': 0, 'role': 'elicit', 'stage': 'elicit'}],
                            source='elicit',
                            iteration=iteration, sql_timeout=self.sql_timeout,
                            num_workers=self.num_workers, exec_logger=self.critic_logger,
                        )

                    # Generate auxiliary SQLs
                    for group_idx in aux_group_indices:
                        aux_type = aux_types.get(group_idx, 'value_check')
                        aux_sqls = generator.generate_auxiliary_sqls(
                            problem=problem, n_aux=M, aux_type=aux_type, suggestions=suggestions,
                            render_prompt_fn=self.render_prompt, llm=self.critic_llm,
                            temperature=self.verifier_temperature, logger=self.logger,
                        )
                        self._execute_and_store_auxiliary(problem, prob_idx, aux_sqls, iteration)
                else:
                    # Base co-evolve: simple elicit
                    pass  # Will be handled in batch below

            # Batch generation for base co-evolve mode
            if not self.use_experience:
                prompts = []
                for problem in problems:
                    schema = problem.schema
                    question = problem.question
                    hint = problem.hint
                    prompt_text = build_elicit_prompt(
                        schema=schema,
                        question=question,
                        hint=hint,
                    )
                    prompts.append(self.render_prompt(prompt_text, phase="elicit"))

                from base.llm_exec import execute_with_generation_config
                outputs = execute_with_generation_config(
                    self.llm, prompts, n=K, temperature=temperature, max_tokens=max_tokens,
                    time_logger=self.time_logger, phase='llm_elicit',
                    extra_metadata={'K': K, 'iteration': iteration, 'stage': 'elicit'},
                    llm_logger=self.llm_logger, llm_phase="elicit", iteration=iteration,
                    problem_indices=[
                        get_problem_log_idx(problem, i)
                        for i, problem in enumerate(problems)
                    ]
                )
                execute_to_pool(
                    problems=problems,
                    responses_or_outputs=outputs,
                    metadata=[
                        {
                            'prob_idx': i,
                            'local_problem_idx': i,
                            'problem_idx': get_problem_log_idx(problem, i),
                            'global_problem_idx': get_problem_log_idx(problem, i),
                            'role': 'elicit',
                            'stage': 'elicit',
                        }
                        for i, problem in enumerate(problems)
                    ],
                    source="elicit",
                    iteration=iteration, sql_timeout=self.sql_timeout,
                    num_workers=self.num_workers, exec_logger=self.critic_logger,
                )
        else:
                self.logger.info(f"=== Round {iteration}: Mutation ===")

                # Build mutation prompts (unified for base and experience modes)
                prompts = []
                metadata = []
                auxiliary_tasks = [] if self.use_experience else None

                for prob_idx, problem in enumerate(problems):
                    if self.skip_evolve_if_consistent and problem.is_consistent:
                        continue

                    pool = problem.pool
                    if pool.size == 0 or (self.use_experience and pool.early_stopped):
                        continue

                    # Early stop check
                    should_skip, skip_reason = self.early_stop_policy.should_stop_problem(
                        pool,
                        K,
                        require_confidence=not self.cluster_no_score,
                    )
                    if should_skip:
                        problem.early_stop = True
                        problem.early_stop_reason = skip_reason
                        pool.mark_early_stop(iteration, skip_reason)
                        top_k, selected = self._select_final_candidates(pool, K, M, iteration)
                        problem.top_k_candidates = top_k
                        problem.selected_candidates = selected
                        continue

                    if not self.use_cluster_mode and not [c for c in pool.candidates if c.score_count > 0]:
                        continue

                    if self.use_cluster_mode:
                        from memory.score import get_top_clusters
                        from memory.score import execution_cluster_key
                        from collections import Counter
                        cluster_reps = get_top_clusters(pool.candidates, top_m=M)
                        if not cluster_reps:
                            continue
                        hash_counts = Counter(
                            execution_cluster_key(c)
                            for c in pool.candidates
                            if execution_cluster_key(c) is not None
                        )
                        cluster_sizes = [hash_counts.get(execution_cluster_key(r), 1) for r in cluster_reps]
                        problem._cluster_reps = cluster_reps
                        problem._cluster_sizes = cluster_sizes
                        problem._prob_idx = prob_idx
                    else:
                        # Original softmax sampling → K/M groups of M candidates each
                        groups = self.select_candidates(
                            pool.candidates, M=M, num_groups=num_payloads,
                            iteration=iteration, T=T, seed=self.seed,
                        )
                        for group_idx, selected_cands in enumerate(groups):
                            if not selected_cands:
                                continue
                            schema = _truncate_config_text(
                                problem.schema,
                                self.cluster_aggregation_max_schema_chars,
                            )
                            question = problem.question
                            hint = problem.hint

                            candidates_section = ""
                            for cand_idx, cand in enumerate(selected_cands, 1):
                                exec_status = generator.format_exec_status(cand.exec_info)
                                candidates_section += f"""### Candidate {cand_idx}
**SQL:**
```sql
{cand.sql}
```
**Execution:** {exec_status}
"""
                                score_status = generator.format_candidate_score_status(cand)
                                if score_status:
                                    candidates_section += f"**Score:** {score_status}\n"
                                if cand.issues:
                                    candidates_section += f"**Issue:** {cand.issues}\n"
                                candidates_section += "\n"

                            cumulative_summary = getattr(problem, 'cumulative_summary', '') or ''
                            summary_section = (
                                f"## Cumulative Summary\n{cumulative_summary}"
                                if cumulative_summary else ""
                            )
                            prompt_text = build_aggregated_mutation_prompt(
                                schema=schema,
                                question=question,
                                hint=hint,
                                num_candidates=len(selected_cands),
                                candidates_section=candidates_section.strip(),
                                summary_section=summary_section,
                            )
                            prompt = self.render_prompt(prompt_text, phase="aggregate")
                            prompts.append(prompt)
                            metadata.append({
                                'prob_idx': prob_idx, 'base_cands': selected_cands,
                                'group_idx': group_idx, 'n_candidates': len(selected_cands),
                                'role': 'aggregate', 'stage': 'mutation',
                            })

                if self.use_cluster_mode:
                    from memory.score import get_all_clusters
                    from base.critic import critic_clusters

                    cl_problems, cl_reps_list, cl_sizes_list = [], [], []
                    for problem in problems:
                        if problem.early_stop or not problem.pool or problem.pool.size == 0:
                            continue
                        reps, sizes = get_all_clusters(problem.pool.candidates)
                        if reps:
                            cl_problems.append(problem)
                            cl_reps_list.append(reps)
                            cl_sizes_list.append(sizes)

                    if cl_problems:
                        if self.pairwise_reward_enabled:
                            ranked_reps_list = [
                                sorted(
                                    reps,
                                    key=lambda c: (
                                        getattr(c, 'utility', float('-inf')),
                                        getattr(c, 'created_iter', 0),
                                    ),
                                    reverse=True,
                                )
                                for reps in cl_reps_list
                            ]
                        else:
                            ranked_reps_list = critic_clusters(
                                problems=cl_problems,
                                cluster_reps_list=cl_reps_list,
                                cluster_sizes_list=cl_sizes_list,
                                render_prompt_fn=self.render_prompt,
                                critic_llm=self.critic_llm,
                                temperature=self.verifier_temperature,
                                max_tokens=self.cluster_critic_max_tokens,
                                logger=self.logger,
                                time_logger=self.time_logger,
                                iteration=iteration,
                            )
                        for problem, ranked_reps, orig_reps, orig_sizes in zip(
                            cl_problems, ranked_reps_list, cl_reps_list, cl_sizes_list
                        ):
                            problem.top_k_candidates = ranked_reps[:K]
                            problem.selected_candidates = [ranked_reps[0]] if ranked_reps else []
                            problem._cluster_ranked_iter = iteration
                            top_m = ranked_reps[:M]
                            size_map = {id(r): s for r, s in zip(orig_reps, orig_sizes)}
                            top_sizes = [size_map.get(id(r), 1) for r in top_m]
                            schema = problem.schema
                            question = problem.question
                            hint = problem.hint

                            clusters_section = ""
                            for cluster_idx, (rep, size) in enumerate(zip(top_m, top_sizes), 1):
                                exec_status = generator.format_exec_status(rep.exec_info)
                                sql_block = generator.format_sql_variants(
                                    generator.get_cluster_sql_variants(
                                        rep,
                                        max_variants=self.cluster_aggregation_max_sql_variants,
                                    ),
                                    max_variants=self.cluster_aggregation_max_sql_variants,
                                )
                                score_status = generator.format_candidate_score_status(rep)
                                score_line = f"**Score:** {score_status}\n" if score_status else ""
                                issue_line = f"**Issue:** {rep.issues}\n" if getattr(rep, 'issues', None) else ""
                                clusters_section += f"""### Cluster {cluster_idx} (size={size})
{sql_block}
**Execution:** {exec_status}
{score_line}
{issue_line}

"""

                            prompt_text = build_cluster_aggregation_prompt(
                                schema=schema,
                                question=question,
                                hint=hint,
                                clusters_section=clusters_section.strip(),
                                num_clusters=len(top_m),
                                best_cluster=1,
                                cumulative_summary=getattr(problem, 'cumulative_summary', '') or '',
                            )
                            prompt = self.render_prompt(prompt_text, phase="aggregate")
                            prob_idx = problems.index(problem)
                            prompts.append(prompt)
                            metadata.append({
                                'prob_idx': prob_idx, 'base_cands': [top_m[0]],
                                'group_idx': 0, 'n_candidates': len(top_m),
                                'role': 'aggregate', 'stage': 'mutation',
                            })

                if not prompts:
                    self.logger.info("[Skip] No candidates to mutate")
                    return problems

                from base.llm_exec import execute_with_generation_config
                mut_prob_indices = [
                    get_problem_log_idx(problems[m['prob_idx']], m['prob_idx'])
                    for m in metadata
                ]
                n_per_prompt = K if self.use_cluster_mode else 1
                outputs = execute_with_generation_config(
                    self.llm, prompts, n=n_per_prompt, temperature=temperature,
                    max_tokens=(
                        min(max_tokens, self.cluster_aggregation_max_tokens)
                        if self.use_cluster_mode and self.cluster_aggregation_max_tokens > 0
                        else max_tokens
                    ),
                    time_logger=self.time_logger, phase='llm_mutation',
                    extra_metadata={'iteration': iteration, 'M': n_per_prompt, 'stage': 'mutation'},
                    llm_logger=self.llm_logger, llm_phase="aggregate", iteration=iteration,
                    problem_indices=mut_prob_indices
                )

                execute_to_pool(
                    problems=problems,
                    responses_or_outputs=outputs,
                    metadata=metadata,
                    source="mutation",
                    iteration=iteration,
                    sql_timeout=self.sql_timeout,
                    num_workers=self.num_workers,
                    exec_logger=self.critic_logger,
                )

                if self.use_cluster_mode and self.cluster_no_score and iteration < T - 1:
                    self._rank_cluster_no_score_checkpoint(problems, K, iteration)

        # ===== Critic Phase =====
        if self.use_verifier:
            if self.cluster_no_score:
                # Cluster mode: no per-round numeric scoring. Cluster
                # ranking/elimination happens in mutation/finalize.
                self.logger.info(
                    "[Skip] Critic: cluster-no-score mode, numeric scoring disabled; "
                    "using cluster ranking/elimination"
                )
            else:
                self.logger.step(f"[LLM] Critic: Scoring candidates...")
                self.time_logger.start('critic')
                total_candidates_scored = critic.critic(
                    problems=problems,
                    render_prompt_fn=self.render_prompt,
                    critic_llm=self.critic_llm,
                    verifier_temperature=self.verifier_temperature,
                    verifier_max_tokens=self.verifier_max_tokens,
                    gamma=self.gamma,
                    consistency_weight=self.consistency_weight,
                    tau=self.tau,
                    consistency_bonus_cap=self.consistency_bonus_cap,
                    consistency_bonus_require_tau_recipient=self.consistency_bonus_require_tau_recipient,
                    logger=self.logger,
                    time_logger=self.time_logger,
                    critic_logger=self.critic_logger,
                    llm_logger=self.llm_logger,
                    iteration=iteration,
                    use_gold_answer_for_teacher=self.use_gold_answer_for_teacher,
                    use_group_critic=self.use_group_critic,
                    group_critic_prompt_name=self.group_critic_prompt,
                    critic_output_checklist=self.critic_output_checklist,
                    use_cluster_mode=self.use_cluster_mode,
                    pairwise_reward_llm=self.pairwise_reward_llm,
                    pairwise_reward_temperature=self.pairwise_reward_temperature,
                    pairwise_reward_max_tokens=self.pairwise_reward_max_tokens,
                    pairwise_reward_add_consistency_bonus=self.pairwise_reward_add_consistency_bonus,
                    pairwise_reward_consistency_weight=self.pairwise_reward_consistency_weight,
                    skip_llm_scoring=self.pairwise_reward_enabled,
                )
                self.time_logger.stop('critic', {'phase': 'critic', 'iteration': iteration})

            # Experience mode: score experience + decide next round strategy
            if self.use_experience:
                self.logger.step(f"[LLM] Critic: Scoring experience...")
                score_results = critic_experience(
                    problems=problems,
                    iteration=iteration,
                    render_prompt_fn=self.render_prompt,
                    critic_llm=self.critic_llm,
                    temperature=self.verifier_temperature,
                    max_tokens=self.verifier_max_tokens,
                    logger=self.logger,
                )

                # Update scores in memory layer
                from memory.score import update_experience_scores
                total_experience_scored = 0
                for prob_idx, scores in score_results.items():
                    pool = problems[prob_idx].pool
                    exp = pool.get_experience(iteration)
                    total_experience_scored += update_experience_scores(exp, scores)

                max_auxiliary = min(2, num_payloads // 2) if num_payloads > 1 else 0
                self.logger.step(f"[LLM] Critic: Deciding next round strategy...")
                next_strategies = critic_router(
                    problems=problems,
                    num_groups=num_payloads,
                    max_auxiliary=max_auxiliary,
                    render_prompt_fn=self.render_prompt,
                    critic_llm=self.critic_llm,
                    temperature=self.verifier_temperature,
                    max_tokens=self.experience_router_max_tokens,
                    iteration=iteration,
                    logger=self.logger,
                )
                for prob_idx, strategy in next_strategies.items():
                    problems[prob_idx]._next_round_strategy = strategy

                total_scored = total_candidates_scored + total_experience_scored
                self.logger.info(f"[Score+Decide] Scored {total_scored} items, decided {len(next_strategies)} strategies")
        else:
            self.logger.info(f"[Skip] Critic: use_verifier=False")

        # ===== Update Pool State =====
        for problem in problems:
            problem.use_cluster_mode = self.use_cluster_mode
            problem.cluster_no_score = self.cluster_no_score
            if problem.early_stop:
                continue
            pool = problem.pool
            if pool.early_stopped:
                continue
            pool.current_iter = max(pool.current_iter, iteration)
            if not (
                self.use_cluster_mode
                and getattr(problem, '_cluster_ranked_iter', None) == iteration
                and problem.top_k_candidates
            ):
                problem.top_k_candidates = pool.get_top_k(K)
            problem.n_valid = pool.valid_size

        # ===== Summary =====
        self._log_summary(problems, iteration)

        # ===== Finalize =====
        should_terminate, reason = self.early_stop_policy.should_terminate_global(problems, iteration, T)
        if iteration == T - 1 or should_terminate:
            if should_terminate:
                self.logger.info(f"[TERMINATE] {reason}")
                for p in problems:
                    p._evolve_terminated = True
                    if not p.pool.early_stopped:
                        p.pool.mark_early_stop(iteration, f"global_terminate: {reason}")

            # Final round: greedy output
            if self.use_cluster_mode:
                from memory.score import get_top_clusters
                from collections import Counter
                from base.critic import critic_clusters
                from memory.score import get_all_clusters

                final_cl_problems, final_reps_list, final_sizes_list = [], [], []
                for problem in problems:
                    pool = problem.pool
                    if pool is None:
                        continue
                    problem.n_valid = pool.valid_size
                    reps, sizes = get_all_clusters(pool.candidates)
                    if reps:
                        if self.pairwise_reward_enabled:
                            ranked_reps = sorted(
                                reps,
                                key=lambda c: (getattr(c, 'utility', float('-inf')), getattr(c, 'created_iter', 0)),
                                reverse=True,
                            )
                            problem.top_k_candidates = ranked_reps[:K]
                            problem.selected_candidates = [ranked_reps[0]]
                            continue
                        final_cl_problems.append(problem)
                        final_reps_list.append(reps)
                        final_sizes_list.append(sizes)
                    else:
                        top_k, selected = self._select_final_candidates(pool, K, M, iteration)
                        problem.top_k_candidates = top_k
                        problem.selected_candidates = selected

                if final_cl_problems:
                    ranked_reps_list = critic_clusters(
                        problems=final_cl_problems,
                        cluster_reps_list=final_reps_list,
                        cluster_sizes_list=final_sizes_list,
                        render_prompt_fn=self.render_prompt,
                        critic_llm=self.critic_llm,
                        temperature=self.verifier_temperature,
                        max_tokens=self.cluster_critic_max_tokens,
                        logger=self.logger,
                        time_logger=self.time_logger,
                        iteration=iteration,
                    )
                    for problem, ranked_reps in zip(final_cl_problems, ranked_reps_list):
                        problem.top_k_candidates = ranked_reps
                        problem.selected_candidates = [ranked_reps[0]]
            else:
                for problem in problems:
                    pool = problem.pool
                    if pool is None:
                        continue
                    top_k, selected = self._select_final_candidates(pool, K, M, iteration)
                    problem.top_k_candidates = top_k
                    problem.n_valid = pool.valid_size
                    problem.selected_candidates = selected

        for problem in problems:
            problem.pool.current_iter = max(problem.pool.current_iter, iteration)

        # Export candidates for this iteration
        if self.debug:
            self.critic_logger.export_candidates_for_iteration(problems, iteration, M)

        return problems

    def _rank_cluster_no_score_checkpoint(self, problems, K: int, iteration: int) -> None:
        """Rank current clusters for non-final cluster-no-score checkpoints."""
        from memory.score import get_all_clusters
        from base.critic import critic_clusters

        cl_problems, reps_list, sizes_list = [], [], []
        for problem in problems:
            if problem.early_stop or not problem.pool or problem.pool.size == 0:
                continue
            reps, sizes = get_all_clusters(problem.pool.candidates)
            if not reps:
                continue
            cl_problems.append(problem)
            reps_list.append(reps)
            sizes_list.append(sizes)

        if not cl_problems:
            return

        ranked_reps_list = critic_clusters(
            problems=cl_problems,
            cluster_reps_list=reps_list,
            cluster_sizes_list=sizes_list,
            render_prompt_fn=self.render_prompt,
            critic_llm=self.critic_llm,
            temperature=self.verifier_temperature,
            max_tokens=self.cluster_critic_max_tokens,
            logger=self.logger,
            time_logger=self.time_logger,
            iteration=iteration,
        )
        for problem, ranked_reps in zip(cl_problems, ranked_reps_list):
            problem.top_k_candidates = ranked_reps[:K]
            problem.selected_candidates = [ranked_reps[0]] if ranked_reps else []
            problem._cluster_ranked_iter = iteration

    def _log_summary(self, problems, iteration: int):
        """Log iteration summary with utility scores and optional experience stats."""
        active = [p for p in problems if not p.early_stop]
        valid_sizes = [p.pool.valid_size for p in active] if active else []
        n_stopped = len(problems) - len(active)

        if not active:
            self.logger.summary(f"Round {iteration}: ALL stopped")
            return

        total_valid = sum(valid_sizes)
        min_valid = min(valid_sizes)
        max_valid = max(valid_sizes)
        avg_valid = total_valid / len(active)

        if self.use_experience:
            exp_sizes = [len(p.pool.experience) for p in active]
            avg_exp = sum(exp_sizes) / len(active)
            self.logger.summary(
                f"Round {iteration}: {n_stopped} stopped, "
                f"avg_valid={avg_valid:.1f}, avg_exp={avg_exp:.1f}"
            )
        elif n_stopped > 0:
            self.logger.summary(
                f"Round {iteration}: {n_stopped} stopped, "
                f"avg valid = {avg_valid:.1f}, min = {min_valid}, max = {max_valid}"
            )
        else:
            self.logger.summary(
                f"Round {iteration}: avg valid = {avg_valid:.1f}, "
                f"min = {min_valid}, max = {max_valid}"
            )

        # Utility score dump per problem
        for prob_idx, problem in enumerate(problems):
            pool = problem.pool
            scored = [c for c in pool.candidates if c.score_count > 0]
            if not scored:
                continue
            db_id = problem.db_id
            scores_str = ", ".join(f"{c.utility:.2f}" for c in scored)
            self.logger.info(
                f"  [Utility] P{prob_idx}({db_id}): [{scores_str}]"
            )

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print configuration."""
        mode = "Co-Evolve + Experience" if self.use_experience else "Co-Evolve"
        self.logger.section(f"{mode} Self-Evolve Configuration:")
        self.logger.info(f"  Model: {self.model_name}")
        self.logger.info(f"  K={K}, M={M}, T={T}, num_payloads={K}")
        self.logger.info(f"  Temperature: {temperature}")
        self.logger.info(f"  Top-p: {os.getenv('TTS2_TOP_P') or os.getenv('TTS2_GENERATION_TOP_P') or 1.0}")
        self.logger.info(f"  Dual model: {self.use_dual_model}")
        if self.use_dual_model:
            self.logger.info(f"  Critic model: {self.critic_model_name}")
        self.logger.info(f"  Use verifier: {self.use_verifier}")
        self.logger.info(f"  Verifier max_tokens: {self.verifier_max_tokens}")
        self.logger.info(f"  Skip evolve if consistent: {self.skip_evolve_if_consistent}")
        self.logger.info(f"  Valid ratio threshold: {self.valid_ratio_threshold}")
        self.logger.info(f"  Consistency threshold: {self.consistency_threshold}")
        self.logger.info(f"  Force evolve: {self.force_evolve}")
        self.logger.info(f"  Group critic prompt: {self.group_critic_prompt}")
        self.logger.info(f"  Critic output checklist: {self.critic_output_checklist}")
        if self.use_cluster_mode:
            self.logger.info(
                "  Cluster aggregation caps: "
                f"critic_max_tokens={self.cluster_critic_max_tokens}, "
                f"max_sql_variants={self.cluster_aggregation_max_sql_variants}, "
                f"max_schema_chars={self.cluster_aggregation_max_schema_chars}, "
                f"max_tokens={self.cluster_aggregation_max_tokens}"
            )
        if self.use_experience:
            self.logger.info(f"  --- Experience ---")
            self.logger.info(f"  Experience top-k: {self.experience_top_k}")
        self.logger.info(f"  --- Score (Eq. 7-8) ---")
        self.logger.info(f"  Gamma: {self.gamma}")
        self.logger.info(f"  Consistency weight (λ_cons): {self.consistency_weight}")
        self.logger.info(f"  Tau: {self.tau}")
        self.logger.info(f"  Early stop tau: {self.early_stop_tau}")
        self.logger.info(f"  Pairwise reward: {self.pairwise_reward_enabled}")
        if self.pairwise_reward_enabled:
            self.logger.info(f"  Reward model: {self.pairwise_reward_model}")
            self.logger.info("  Reward model scores valid candidates and replaces normal critic scoring")
            self.logger.info(
                "  Reward rerank generator/reward GPU memory: "
                f"{self.pairwise_reward_generator_gpu_memory_utilization}/"
                f"{self.pairwise_reward_gpu_memory_utilization}"
            )
            self.logger.info(f"  Reward model temp/max_tokens: {self.pairwise_reward_temperature}/{self.pairwise_reward_max_tokens}")
        self.logger.info(f"  --- Early Stop ---")
        self.logger.info(f"  Min rounds: {self.min_rounds}")
        self.logger.info(f"  Min active ratio: {self.min_active_ratio}")
        self.logger.info(f"  Debug: {self.debug}")
