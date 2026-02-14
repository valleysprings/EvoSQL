"""
Lineage-Based Self-Evolve (Critic-Guided Evolution).

Unified evolution approach with LLM-based scoring and target-directed mutation.
Optionally enables experience accumulation and adaptive routing via use_experience flag.

Key Architecture:
- Two unified operators:
  1. Execute: Generate → SQL extraction → Execute → Add to pool
  2. Critic: LLM scoring + mutation target selection (one vLLM call)

Flow (base lineage):
- Round 0: Elicit → Execute → Critic
- Round 1+: Mutate (using targets from previous round) → Execute → Critic

Flow (with use_experience=True):
- Round 0: Router (pre-eval) → Generate (solutions + auxiliary) → Execute → Critic → Score experience → Decide
- Round 1+: Generate (mutations + auxiliary per strategy) → Execute → Critic → Score experience → Decide
"""

import os
import sys
import yaml
import random
from typing import List, Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from prompt.inference import build_elicit_prompt
from base import critic, generator
from memory.router import critic_router, critic_experience
from memory.pool import Pool
from memory.selection import softmax_sampling
from memory.executor import execute_to_pool
from base.early_stop import EarlyStopPolicy
from utils.parser.llm import extract_sql_from_response
from utils.logger.llm_logger import LLMLogger


def _load_config():
    """Load configuration from evolve_config.yaml."""
    config_path = os.path.join(os.path.dirname(__file__), '../config/evolve_config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


_CONFIG = _load_config()


class LineageEvolve:
    """
    Lineage-based Self-Evolve with LLM critic scoring.

    When use_experience=True, enables adaptive features:
    - Router-based difficulty assessment and strategy routing
    - Auxiliary SQL generation for experience accumulation
    - Experience scoring and distribution across rounds
    """

    def __init__(
        self,
        model_name: str,
        # Dual model support
        critic_model_name: str,
        critic_tp_size: int,
        # Verifier
        use_verifier: bool,
        verifier_temperature: float,
        verifier_max_tokens: int,
        # Consistency check
        consistency_threshold: float,
        valid_ratio_threshold: float,
        skip_evolve_if_consistent: bool,
        # Evolution strategy
        force_evolve: bool,
        none_supplement_ratio: float,
        max_candidates_per_target: int,
        # Score computation
        gamma: float,
        consistency_weight: float,
        ucb_kappa: float,
        consistency_conf_threshold: float,
        # Global early stop
        min_active_ratio: float,
        # Selection (softmax sampling)
        use_linear_decay: bool,
        temperature_start: float,
        temperature_end: float,
        temperature_default: float,
        score_offset: float,
        # Experience mode (adaptive features)
        use_experience: bool = False,
        experience_top_k: int = 3,
        # Verification SQL
        use_verification: bool = False,
        verification_top_k: int = 3,
        verification_temperature: float = 0.6,
        # Model / runtime
        tp_size: int = 1,
        dtype: str = "auto",
        seed: int = 42,
        # Logging
        logger=None,
        time_logger=None,
        # Execution
        num_workers: int = 4,
        sql_timeout: int = 30,
        # Output / metadata
        verbose: bool = False,
        eval_base: str = "eval_tmp",
        limit_prefix: str = "",
        method_tag: str = "lineage",
        dataset: str = "bird",
        variant: str = "origin",
        model_tag: str = "",
        # Debug
        debug: bool = False,
    ):
        # Model
        self.model_name = model_name
        self.tp_size = tp_size
        self.dtype = dtype
        self.seed = seed

        # Dual model support
        self.critic_model_name = critic_model_name
        self.critic_tp_size = critic_tp_size
        self.use_dual_model = critic_model_name is not None and critic_model_name != model_name
        self.critic_llm = None

        # Verifier settings
        self.use_verifier = use_verifier
        self.verifier_temperature = verifier_temperature
        self.verifier_max_tokens = verifier_max_tokens

        # Consistency check
        self.consistency_threshold = consistency_threshold
        self.valid_ratio_threshold = valid_ratio_threshold
        self.skip_evolve_if_consistent = skip_evolve_if_consistent

        # Evolution strategy
        self.force_evolve = force_evolve
        self.none_supplement_ratio = none_supplement_ratio
        self.max_candidates_per_target = max_candidates_per_target

        # Score computation
        self.gamma = gamma
        self.consistency_weight = consistency_weight
        self.ucb_kappa = ucb_kappa
        self.consistency_conf_threshold = consistency_conf_threshold
        self.min_active_ratio = min_active_ratio

        # Selection (softmax sampling)
        self.use_linear_decay = use_linear_decay
        self.temperature_start = temperature_start
        self.temperature_end = temperature_end
        self.temperature_default = temperature_default
        self.score_offset = score_offset

        # Experience mode (adaptive features)
        self.use_experience = use_experience
        self.experience_top_k = experience_top_k

        # Verification SQL
        self.use_verification = use_verification
        self.verification_top_k = verification_top_k
        self.verification_temperature = verification_temperature

        # Logging
        self.logger = logger
        self.time_logger = time_logger

        # Execution
        self.num_workers = num_workers
        self.sql_timeout = sql_timeout

        # Output / metadata
        self.verbose = verbose
        self.eval_base = eval_base
        self.limit_prefix = limit_prefix
        self.method_tag = method_tag
        self.dataset = dataset
        self.variant = variant
        self.model_tag = model_tag

        # Debug
        self.debug = debug
        self.debug_config = {}

        # Early stop policy
        self.early_stop_policy = EarlyStopPolicy(
            candidate_conf_threshold=10.0,
            candidate_stop_on_none=True,
            problem_enabled=True,
            problem_conf_threshold=10.0,
            problem_consistency_ratio=0.75,
            problem_min_valid_ratio=1.0,
            global_active_ratio=min_active_ratio,
        )

    def render_prompt(self, prompt: str, phase: str = "elicit") -> str:
        """Render prompt with system prompt via chat template.

        Args:
            prompt: User message content
            phase: One of 'elicit', 'aggregate', 'critic'
        """
        from prompt.system import (
            SQL_EXPERT_SYSTEM_ELICIT,
            SQL_EXPERT_SYSTEM_AGGREGATE,
            SQL_EXPERT_SYSTEM_CRITIC,
        )

        system_map = {
            "elicit": SQL_EXPERT_SYSTEM_ELICIT,
            "aggregate": SQL_EXPERT_SYSTEM_AGGREGATE,
            "critic": SQL_EXPERT_SYSTEM_CRITIC,
        }
        system_prompt = system_map.get(phase, SQL_EXPERT_SYSTEM_ELICIT)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def setup(self):
        """Initialize model(s) and tokenizer(s)."""
        from transformers import AutoTokenizer
        from config import create_llm

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            local_files_only=True
        )

        # Log directory for all debug loggers
        if self.method_tag == "single_turn":
            llm_log_dir = os.path.join('logs', 'single_turn', self.limit_prefix, self.dataset, self.variant)
        else:
            llm_log_dir = os.path.join('logs', 'multi_turn', self.limit_prefix, self.method_tag, self.dataset, self.variant)

        from utils.logger.critic_logger import CriticLogger
        self.critic_logger = CriticLogger(
            log_dir=llm_log_dir if self.debug else None,
            enabled=self.debug,
            model_tag=self.model_tag,
        )

        self.llm_logger = LLMLogger(
            log_dir=llm_log_dir if self.debug else None,
            model_tag=self.model_tag,
            enabled=self.debug,
        )

        self.logger.info(f"Loading generator model: {self.model_name}")
        import torch
        n_gpus = torch.cuda.device_count()
        self.logger.info(f"Detected {n_gpus} GPUs")

        if self.use_dual_model:
            self.llm = create_llm(
                model_name=self.model_name,
                tp_size=self.tp_size,
                dtype=self.dtype,
                seed=self.seed,
                gpu_memory_utilization=0.45,
            )
            self.logger.info(f"Loading critic model: {self.critic_model_name}")
            self.critic_llm = create_llm(
                model_name=self.critic_model_name,
                tp_size=self.critic_tp_size,
                dtype=self.dtype,
                seed=self.seed,
                gpu_memory_utilization=0.45,
            )
        else:
            self.llm = create_llm(
                model_name=self.model_name,
                tp_size=self.tp_size,
                dtype=self.dtype,
                seed=self.seed
            )
            self.critic_llm = self.llm

    def _generate_with_vllm(
        self,
        prompts: List[str],
        K: int,
        temperature: float,
        max_tokens: int,
        phase: str = "generate",
        iteration: int = 0,
    ) -> List[List[str]]:
        """Generate K candidates for each prompt using vLLM."""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            n=K,
            temperature=temperature,
            max_tokens=max_tokens
        )

        # Time vLLM generation
        self.time_logger.start(f'vllm_{phase}')
        outputs = self.llm.generate(prompts, sampling_params)
        self.time_logger.stop(f'vllm_{phase}', {
            'num_prompts': len(prompts),
            'K': K,
            'iteration': iteration,
        })

        all_responses = []
        for output in outputs:
            responses = [o.text for o in output.outputs]
            all_responses.append(responses)

        # Log to LLM logger
        self.llm_logger.log(
            phase=phase,
            iteration=iteration,
            prompts=prompts,
            responses=all_responses,
            problem_indices=list(range(len(prompts))),
            sampling_params={'n': K, 'temperature': temperature, 'max_tokens': max_tokens},
        )

        return all_responses

    def select_candidates(self, candidates: List[Dict], M: int, **kwargs) -> List[List[Dict]]:
        """
        Select candidates using softmax sampling over UCB scores (Eq. 10).

        UCB scores already incorporate utility (Eq. 7) and exploration (Eq. 9),
        so no separate consistency_bonuses are needed.

        Returns:
            List of groups, each containing M selected candidates
        """
        num_groups = kwargs.get('num_groups', 1)
        iteration = kwargs.get('iteration', 0)
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed)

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

    def build_prompt(self, problem, iteration: int, base_candidate=None, **kwargs) -> str:
        """Build prompt based on iteration."""
        if iteration == 0:
            input_seq = problem.prompt
            prompt = build_elicit_prompt(input_seq)
            phase = "elicit"
        else:
            candidates = [base_candidate] if base_candidate else []
            method = "adaptive" if self.use_experience else "lineage"
            experience = [] if self.use_experience else None
            prompt = generator.build_aggregated_prompt(
                problem=problem,
                candidates=candidates,
                render_prompt_fn=self.render_prompt,
                method=method,
                experience=experience,
            )
            return prompt  # Already rendered

        return self.render_prompt(prompt, phase=phase)

    def _build_aggregated_prompt(self, problem, candidates, iteration: int, experience: list = None) -> str:
        """Build aggregated mutation prompt for a group of candidates."""
        method = "adaptive" if self.use_experience else "lineage"
        return generator.build_aggregated_prompt(
            problem=problem,
            candidates=candidates,
            render_prompt_fn=self.render_prompt,
            method=method,
            experience=experience if self.use_experience else None,
        )

    def _build_mutation_prompts(self, problems, K: int, M: int, T: int, iteration: int) -> tuple:
        """Build mutation prompts for Round 1+ (base lineage, no experience)."""
        num_groups = K // M
        prompts = []
        metadata = []

        for prob_idx, problem in enumerate(problems):
            if self.skip_evolve_if_consistent and problem.is_consistent:
                continue

            pool = problem.pool
            if pool.size == 0:
                continue

            # Early stop check
            should_skip, skip_reason = self.early_stop_policy.should_stop_problem(pool, K)
            if should_skip:
                problem.early_stop = True
                problem.early_stop_reason = skip_reason
                pool.mark_early_stop(iteration, skip_reason)
                continue

            all_scored = [c for c in pool.candidates if c.score_count > 0]
            if not all_scored:
                continue

            # Group candidates for mutation
            groups = self.select_candidates(
                pool.candidates,
                M=M,
                num_groups=num_groups,
                iteration=iteration,
                T=T,
                seed=self.seed,
            )

            for group_idx, selected_cands in enumerate(groups):
                if not selected_cands:
                    continue

                prompt = self._build_aggregated_prompt(problem, selected_cands, iteration)
                prompts.append(prompt)
                metadata.append({
                    'prob_idx': prob_idx,
                    'base_cands': selected_cands,
                    'group_idx': group_idx,
                    'n_candidates': len(selected_cands),
                })

        return prompts, metadata

    # =========================================================================
    # Experience Mode Methods (only active when use_experience=True)
    # =========================================================================

    def _run_initial_round(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
        num_groups: int,
    ):
        """Round 0 with experience: Router (pre-eval) -> Generate (solutions + auxiliary)."""
        self.logger.step("[Round 0] Pre-evaluate + Initial Generation")

        max_auxiliary = min(2, num_groups // 2) if num_groups > 1 else 0

        # Pre-evaluate via router
        strategies = critic_router(
            problems=problems,
            num_groups=num_groups,
            max_auxiliary=max_auxiliary,
            render_prompt_fn=self.render_prompt,
            critic_llm=self.critic_llm,
            temperature=self.verifier_temperature,
            iteration=None,  # Pre-evaluation mode
            logger=self.logger,
        )

        # Generate based on strategies
        for prob_idx, problem in enumerate(problems):
            strategy = strategies.get(prob_idx, {})
            auxiliary_group_indices = strategy.get('auxiliary_groups', [])
            aux_types = strategy.get('auxiliary_types', {})
            suggestions = strategy.get('suggestions', [])

            n_aux_groups = len(auxiliary_group_indices)
            n_sol_groups = num_groups - n_aux_groups

            self.logger.info(
                f"Problem {prob_idx}: {n_sol_groups} solution groups, "
                f"{n_aux_groups} auxiliary groups (indices: {auxiliary_group_indices})"
            )

            # Generate normal solutions
            n_solutions = n_sol_groups * M
            if n_solutions > 0:
                self._generate_solutions(problem, n_solutions, temperature, max_tokens, iteration)

            # Generate auxiliary SQLs
            for group_idx in auxiliary_group_indices:
                aux_type = aux_types.get(group_idx, 'value_check')
                aux_sqls = generator.generate_auxiliary_sqls(
                    problem=problem,
                    n_aux=M,
                    aux_type=aux_type,
                    suggestions=suggestions,
                    render_prompt_fn=self.render_prompt,
                    llm=self.critic_llm,
                    temperature=self.verifier_temperature,
                    logger=self.logger,
                )
                self._execute_and_store_auxiliary(problem, prob_idx, aux_sqls, iteration)

    def _run_mutation_round(
        self,
        problems,
        K: int,
        M: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
        T: int,
        num_groups: int,
    ):
        """Round 1+ with experience: Mutation with experience context + strategy from previous Decide."""
        self.logger.step(f"[Round {iteration}] Mutation with Experience")

        prompts = []
        prompt_metadata = []
        auxiliary_tasks = []

        for prob_idx, problem in enumerate(problems):
            if self.skip_evolve_if_consistent and problem.is_consistent:
                continue

            pool = problem.pool
            if pool.early_stopped:
                continue

            # Early stop check
            should_skip, skip_reason = self.early_stop_policy.should_stop_problem(pool, K)
            if should_skip:
                problem.early_stop = True
                problem.early_stop_reason = skip_reason
                pool.mark_early_stop(iteration, skip_reason)
                continue

            scored_candidates = [c for c in pool.candidates if c.score_count > 0]
            if not scored_candidates:
                continue

            # Get strategy from previous round's Decide
            strategy = problem._next_round_strategy or {}
            aux_groups = set(strategy.get('auxiliary_groups', []))
            aux_types = strategy.get('auxiliary_types', {})
            suggestions = strategy.get('suggestions', [])

            # Softmax sampling
            groups = self.select_candidates(
                pool.candidates,
                M=M,
                num_groups=num_groups,
                iteration=iteration,
                T=T,
                seed=self.seed,
            )

            # Get distributed experience
            experience = pool.get_distributed_experience(iteration, top_k=self.experience_top_k)

            for group_idx, group_candidates in enumerate(groups):
                if not group_candidates:
                    continue

                if group_idx in aux_groups:
                    aux_type = aux_types.get(group_idx, 'value_check')
                    auxiliary_tasks.append({
                        'problem': problem,
                        'prob_idx': prob_idx,
                        'n_aux': M,
                        'aux_type': aux_type,
                        'suggestions': suggestions,
                        'iteration': iteration,
                    })
                else:
                    prompt = self._build_aggregated_prompt(problem, group_candidates, iteration, experience)
                    prompts.append(prompt)
                    prompt_metadata.append({
                        'prob_idx': prob_idx,
                        'base_cands': group_candidates,
                        'group_idx': group_idx,
                        'n_candidates': len(group_candidates),
                    })

        # Generate auxiliary SQLs
        if auxiliary_tasks:
            self.logger.info(f"[Auxiliary] Generating {len(auxiliary_tasks)} auxiliary SQL batches")
            for task in auxiliary_tasks:
                aux_sqls = generator.generate_auxiliary_sqls(
                    problem=task['problem'],
                    n_aux=task['n_aux'],
                    aux_type=task['aux_type'],
                    suggestions=task['suggestions'],
                    render_prompt_fn=self.render_prompt,
                    llm=self.critic_llm,
                    temperature=self.verifier_temperature,
                    logger=self.logger,
                )
                self._execute_and_store_auxiliary(
                    task['problem'], task['prob_idx'], aux_sqls, task['iteration']
                )

        if not prompts:
            self.logger.info("[Skip] No candidates to mutate")
            return

        # Generate mutations
        from vllm import SamplingParams
        sampling_params = SamplingParams(n=M, temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.generate(prompts, sampling_params)

        execute_to_pool(
            problems=problems,
            responses_or_outputs=outputs,
            metadata=prompt_metadata,
            source='mutation',
            iteration=iteration,

            sql_timeout=self.sql_timeout,
            num_workers=self.num_workers,
            exec_logger=self.critic_logger,
        )

    def _generate_solutions(
        self,
        problem,
        n: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
    ):
        """Generate n solution SQLs for a problem (experience mode, round 0)."""
        from vllm import SamplingParams

        prompt = problem.prompt
        rendered = self.render_prompt(prompt)

        sampling_params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.generate([rendered], sampling_params)

        responses = [[o.text for o in outputs[0].outputs]]
        execute_to_pool(
            problems=[problem],
            responses_or_outputs=responses,
            source='elicit',
            iteration=iteration,

            sql_timeout=self.sql_timeout,
            num_workers=self.num_workers,
            exec_logger=self.critic_logger,
        )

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
                    problem_idx=prob_idx,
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
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)
        num_groups = K // M

        # Initialize pools
        for problem in problems:
            if problem.pool is None:
                problem.pool = Pool()
            if self.use_experience and problem._next_round_strategy is None:
                pass  # Already None by default

        n_stopped = sum(1 for p in problems if p.early_stop)
        if n_stopped > 0 and iteration > 0:
            self.logger.info(f"[Early Stop] {n_stopped}/{len(problems)} already stopped")

        self.logger.section(f"Iteration {iteration}/{T-1}")

        # ===== Generator Phase =====
        if self.use_experience:
            # Experience mode: router-guided generation
            if iteration == 0:
                self._run_initial_round(problems, K, M, temperature, max_tokens, iteration, num_groups)
            else:
                self._run_mutation_round(problems, K, M, temperature, max_tokens, iteration, T, num_groups)
        else:
            # Base lineage mode
            if iteration == 0:
                self.logger.info(f"=== Round 0: Elicit ===")
                prompts = [self.build_prompt(p, 0) for p in problems]
                responses = self._generate_with_vllm(prompts, K, temperature, max_tokens, phase="elicit", iteration=iteration)

                # LLM log: elicit
                self.llm_logger.log(
                    phase="elicit", iteration=iteration,
                    prompts=prompts, responses=responses,
                    problem_indices=list(range(len(problems))),
                    sampling_params={'n': K, 'temperature': temperature, 'max_tokens': max_tokens},
                )

                execute_to_pool(
                    problems=problems,
                    responses_or_outputs=responses,
                    source="elicit",
                    iteration=iteration,
                    sql_timeout=self.sql_timeout,
                    num_workers=self.num_workers,
                    exec_logger=self.critic_logger,
                )
            else:
                self.logger.info(f"=== Round {iteration}: Mutation ===")
                prompts, metadata = self._build_mutation_prompts(problems, K, M, T, iteration)

                if not prompts:
                    self.logger.info("[Skip] No candidates to mutate")
                    return problems

                from vllm import SamplingParams
                params = SamplingParams(n=M, temperature=temperature, max_tokens=max_tokens)
                outputs = self.llm.generate(prompts, params)

                # LLM log: mutation
                mut_responses = [[o.text for o in out.outputs] for out in outputs]
                mut_prob_indices = [m['prob_idx'] for m in metadata]
                self.llm_logger.log(
                    phase="mutation", iteration=iteration,
                    prompts=prompts, responses=mut_responses,
                    problem_indices=mut_prob_indices,
                    sampling_params={'n': M, 'temperature': temperature, 'max_tokens': max_tokens},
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

        # ===== Critic Phase =====
        if self.use_verifier:
            self.logger.step(f"[vLLM] Critic: Scoring candidates...")
            self.time_logger.start('critic')
            total_candidates_scored = critic.critic(
                problems=problems,
                render_prompt_fn=self.render_prompt,
                critic_llm=self.critic_llm,
                verifier_temperature=self.verifier_temperature,
                verifier_max_tokens=self.verifier_max_tokens,
                gamma=self.gamma,
                consistency_weight=self.consistency_weight,
                ucb_kappa=self.ucb_kappa,
                conf_threshold=self.consistency_conf_threshold,
                logger=self.logger,
                time_logger=self.time_logger,
                critic_logger=self.critic_logger,
                llm_logger=self.llm_logger,
                iteration=iteration,
            )
            self.time_logger.stop('critic', {'phase': 'critic', 'iteration': iteration})

            # Experience mode: score experience + decide next round strategy
            if self.use_experience:
                self.logger.step(f"[vLLM] Critic: Scoring experience...")
                total_experience_scored = critic_experience(
                    problems=problems,
                    iteration=iteration,
                    render_prompt_fn=self.render_prompt,
                    critic_llm=self.critic_llm,
                    temperature=self.verifier_temperature,
                    max_tokens=self.verifier_max_tokens,
                    logger=self.logger,
                )

                max_auxiliary = min(2, num_groups // 2) if num_groups > 1 else 0
                self.logger.step(f"[vLLM] Critic: Deciding next round strategy...")
                next_strategies = critic_router(
                    problems=problems,
                    num_groups=num_groups,
                    max_auxiliary=max_auxiliary,
                    render_prompt_fn=self.render_prompt,
                    critic_llm=self.critic_llm,
                    temperature=self.verifier_temperature,
                    max_tokens=1024,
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
            if problem.early_stop:
                continue
            pool = problem.pool
            if pool.early_stopped:
                continue
            pool.current_iter = max(pool.current_iter, iteration)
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

            for problem in problems:
                pool = problem.pool
                if pool is None:
                    continue
                top_k = pool.get_top_k(
                    K, t=iteration,
                    valid_only=True,
                )
                problem.top_k_candidates = top_k
                problem.n_valid = pool.valid_size
                problem.selected_candidates = top_k[:M] if top_k else []

        for problem in problems:
            problem.pool.current_iter = max(problem.pool.current_iter, iteration)

        return problems

    def _log_summary(self, problems, iteration: int):
        """Log iteration summary with UCB scores and optional experience stats."""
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

        # UCB score dump per problem
        for prob_idx, problem in enumerate(problems):
            pool = problem.pool
            scored = [c for c in pool.candidates if c.score_count > 0]
            if not scored:
                continue
            scored.sort(key=lambda c: c.ucb_score, reverse=True)
            db_id = problem.db_id
            scores_str = ", ".join(f"{c.ucb_score:.2f}" for c in scored[:10])
            suffix = f" ... ({len(scored)} total)" if len(scored) > 10 else ""
            self.logger.info(
                f"  [UCB] P{prob_idx}({db_id}): [{scores_str}{suffix}]"
            )

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print configuration."""
        mode = "Lineage + Experience" if self.use_experience else "Lineage"
        self.logger.section(f"{mode} Self-Evolve Configuration:")
        self.logger.info(f"  Model: {self.model_name}")
        self.logger.info(f"  K={K}, M={M}, T={T}, num_groups={K//M}")
        self.logger.info(f"  Temperature: {temperature}")
        self.logger.info(f"  Dual model: {self.use_dual_model}")
        if self.use_dual_model:
            self.logger.info(f"  Critic model: {self.critic_model_name}")
        self.logger.info(f"  Use verifier: {self.use_verifier}")
        self.logger.info(f"  Verifier max_tokens: {self.verifier_max_tokens}")
        self.logger.info(f"  Skip evolve if consistent: {self.skip_evolve_if_consistent}")
        self.logger.info(f"  Consistency threshold: {self.consistency_threshold}")
        self.logger.info(f"  Force evolve: {self.force_evolve}")
        if self.use_experience:
            self.logger.info(f"  --- Experience ---")
            self.logger.info(f"  Experience top-k: {self.experience_top_k}")
        self.logger.info(f"  --- Score (Eq. 7-9) ---")
        self.logger.info(f"  Gamma: {self.gamma}")
        self.logger.info(f"  Consistency weight (λ_cons): {self.consistency_weight}")
        self.logger.info(f"  UCB kappa (κ): {self.ucb_kappa}")
        self.logger.info(f"  Consistency conf threshold (s0): {self.consistency_conf_threshold}")
        self.logger.info(f"  --- Early Stop ---")
        self.logger.info(f"  Min active ratio: {self.min_active_ratio}")
        self.logger.info(f"  Debug: {self.debug}")
