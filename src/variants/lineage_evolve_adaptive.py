"""
Lineage-Evolve Adaptive - Critic-guided adaptive generation with experience accumulation.

Key design:
1. Critic FIRST evaluates difficulty and decides generation strategy per group
2. Groups generate either auxiliary SQL or normal solutions (not mixed)
3. Experience accumulates across rounds and is distributed to all groups
4. Candidates and experience both deduplicated and scored

Flow:
1. Critic (Pre-evaluate): Judge difficulty, decide which groups generate auxiliary SQL
2. Generate: Groups produce either auxiliary SQL or normal solutions
3. Execute: Run all SQLs
4. Store: Solutions -> pool.candidates, Auxiliary -> pool.experience
5. Score: Score all candidates + experience (usefulness)
6. Distribute:
   - candidates: softmax sampling M per group
   - experience: accumulate all, top-k if needed
7. Aggregation: Combine candidates + experience for next round
"""

import os
import yaml
import random
from typing import List, Dict, Optional
from vllm import SamplingParams

from base.base_evolve import BaseSelfEvolve
from memory.pool import ProblemState
from memory.selection import softmax_sampling
from memory.score import compute_consistency_bonuses
from memory.executor import execute_to_pool
from base.early_stop import EarlyStopPolicy
from op import (
    pre_evaluate_groups,
    generate_and_execute_auxiliary,
    score_and_decide_parallel,
    run_overgen,
)
from prompt import build_elicit_prompt
from prompt.lineage_prompts_adaptive import (
    pre_evaluate_groups as pre_evaluate_groups_prompt,
    generate_auxiliary_sql as generate_auxiliary_sql_prompt,
    score_candidates_and_experience as score_candidates_and_experience_prompt,
    decide_next_round_strategy as decide_next_round_strategy_prompt,
    aggregated_mutation_adaptive,
)
from utils.parser.llm import extract_sql_from_response


def _load_config():
    """Load configuration from llm_config.yaml."""
    config_path = os.path.join(os.path.dirname(__file__), '../config/llm_config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


_CONFIG = _load_config()


class LineageEvolveAdaptive(BaseSelfEvolve):
    """Lineage-based Self-Evolve with Adaptive Critic-guided generation."""

    def __init__(
        self,
        model_name: str,
        # Dual model support
        critic_model_name: str = None,
        critic_tp_size: int = 1,
        # Verifier
        use_verifier: bool = True,
        verifier_temperature: float = None,
        verifier_max_tokens: int = None,
        # Consistency
        consistency_threshold: float = None,
        valid_ratio_threshold: float = None,
        skip_evolve_if_consistent: bool = True,
        # Evolution
        force_evolve: bool = False,
        # Over-sampling
        rollout_multiplier: int = 1,
        # Score
        gamma: float = 0.9,
        consistency_weight: float = 0.6,
        # Global early stop
        min_active_ratio: float = 0.1,
        # Auxiliary SQL
        max_auxiliary_groups: int = 2,
        auxiliary_temperature: float = 0.3,
        experience_top_k: int = 10,
        # Debug
        debug: bool = False,
        **kwargs
    ):
        super().__init__(model_name, debug=debug, **kwargs)

        # Dual model support
        self.critic_model_name = critic_model_name
        self.critic_tp_size = critic_tp_size
        self.use_dual_model = critic_model_name is not None and critic_model_name != model_name
        self.critic_llm = None

        # Load defaults from config
        critic_cfg = _CONFIG.get('critic', {})
        consistency_cfg = _CONFIG.get('consistency', {})

        self.use_verifier = use_verifier
        self.verifier_temperature = verifier_temperature or critic_cfg.get('temperature', 0.3)
        self.verifier_max_tokens = verifier_max_tokens or critic_cfg.get('max_tokens', 2048)
        self.consistency_threshold = consistency_threshold or consistency_cfg.get('consistency_threshold', 0.9)
        self.valid_ratio_threshold = valid_ratio_threshold or consistency_cfg.get('valid_ratio_threshold', 0.9)
        self.skip_evolve_if_consistent = skip_evolve_if_consistent
        self.force_evolve = force_evolve
        self.rollout_multiplier = rollout_multiplier
        self.gamma = gamma
        self.consistency_weight = consistency_weight
        self.min_active_ratio = min_active_ratio

        # Auxiliary SQL
        self.max_auxiliary_groups = max_auxiliary_groups
        self.auxiliary_temperature = auxiliary_temperature
        self.experience_top_k = experience_top_k

        # Debug
        self.debug = debug
        self.verbose = debug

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

    def setup(self):
        """Initialize model(s) and tokenizer(s)."""
        from transformers import AutoTokenizer
        from config import create_llm

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            local_files_only=True
        )

        self.logger.info(f"Loading generator model: {self.model_name}")
        import torch
        n_gpus = torch.cuda.device_count()
        self.logger.info(f"Detected {n_gpus} GPUs")

        if self.use_dual_model:
            # Dual model: both models share GPUs with half memory each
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
            self.logger.info(f"Dual model: generator and critic sharing {n_gpus} GPUs with 45% memory each")
        else:
            # Single model: use full memory
            self.llm = create_llm(
                model_name=self.model_name,
                tp_size=self.tp_size,
                dtype=self.dtype,
                seed=self.seed
            )
            self.critic_llm = self.llm
            self.logger.info(f"Single model for both generation and scoring")

    def get_extra_problem_fields(self, row: Dict) -> Dict:
        return {'is_consistent': False, 'selected_candidates': []}

    def build_prompt(self, problem: Dict, iteration: int, base_candidate: Optional[Dict] = None, **kwargs) -> str:
        """Build prompt based on iteration (for overgen compatibility)."""
        question = problem['orig_prompt']

        if iteration == 0:
            prompt = build_elicit_prompt(question)
            phase = "elicit"
        else:
            candidates = [base_candidate] if base_candidate else []
            prompt = aggregated_mutation_adaptive(question, candidates, experience=[])
            phase = "aggregate"

        return self.render_prompt(prompt, phase=phase)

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
        """Run one iteration of adaptive evolution."""
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)
        num_groups = K // M

        # Initialize pools
        for problem in problems:
            if 'pool' not in problem:
                problem['pool'] = ProblemState()
            # Initialize next_round_strategy if not present
            if '_next_round_strategy' not in problem:
                problem['_next_round_strategy'] = None

        n_stopped = sum(1 for p in problems if p.get('early_stop', False))
        if n_stopped > 0 and iteration > 0:
            self.logger.info(f"[Early Stop] {n_stopped}/{len(problems)} already stopped")

        self.logger.section(f"Iteration {iteration}/{T-1}")

        # ===== Generation Phase =====
        if iteration == 0:
            self._run_initial_round(problems, K, M, temperature, max_tokens, iteration, num_groups)
        else:
            # Use strategy from previous round's Decide
            self._run_mutation_round(problems, K, M, temperature, max_tokens, iteration, T, num_groups)

        # ===== Over-gen Phase =====
        def _overgen_execute(probs, resps, **kw):
            return execute_to_pool(
                problems=probs,
                responses_or_outputs=resps,
                extract_sql_fn=extract_sql_from_response,
                execute_batch_fn=self.execute_batch,
                sql_timeout=self.sql_timeout,
                num_workers=self.num_workers,
                exec_logger=self.exec_logger,
                **kw
            )

        run_overgen(
            problems, K, self.rollout_multiplier,
            self.generate_candidates, _overgen_execute,
            self.build_prompt, temperature, max_tokens, iteration,
            logger=self.logger
        )

        # ===== Parallel Score + Decide Phase =====
        # This is the key change: score candidates AND decide next round strategy in one vLLM call
        if self.use_verifier:
            self.logger.step(f"[vLLM] Critic: Parallel Score + Decide...")
            total_scored, next_strategies = score_and_decide_parallel(
                problems=problems,
                num_groups=num_groups,
                max_auxiliary=self.max_auxiliary_groups,
                iteration=iteration,
                build_score_prompt_fn=score_candidates_and_experience_prompt,
                build_decide_prompt_fn=decide_next_round_strategy_prompt,
                render_prompt_fn=self.render_prompt,
                critic_llm=self.critic_llm,
                score_temperature=self.verifier_temperature,
                score_max_tokens=self.verifier_max_tokens,
                gamma=self.gamma,
                consistency_weight=self.consistency_weight,
                decide_temperature=self.verifier_temperature,
                decide_max_tokens=1024,
                logger=self.logger,
            )

            # Store next round strategies for each problem
            for prob_idx, strategy in next_strategies.items():
                problems[prob_idx]['_next_round_strategy'] = strategy

            self.logger.info(f"[Score+Decide] Scored {total_scored} candidates, decided {len(next_strategies)} strategies")

        # ===== Update Pool State =====
        for problem in problems:
            pool = problem['pool']
            if pool.early_stopped:
                continue
            pool.mark_invalid_zero()
            pool.current_iter = max(pool.current_iter, iteration)
            problem['top_k_candidates'] = pool.get_top_k(K)
            problem['n_valid'] = pool.valid_size

        # Summary
        self._log_summary(problems, iteration)

        # Finalize
        should_terminate, reason = self.early_stop_policy.should_terminate_global(problems, iteration, T)
        if iteration == T - 1 or should_terminate:
            if should_terminate:
                self.logger.info(f"[TERMINATE] {reason}")
                for p in problems:
                    p['_evolve_terminated'] = True
                    if not p['pool'].early_stopped:
                        p['pool'].mark_early_stop(iteration, f"global_terminate: {reason}")
            self.early_stop_policy.finalize_problems(
                problems, K, M, iteration,
                self.gamma, self.consistency_weight, self.seed
            )

        return problems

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
        """Round 0: Pre-evaluate + Generate based on difficulty."""
        self.logger.step("[Round 0] Pre-evaluate + Initial Generation")

        # Pre-evaluate
        strategies = pre_evaluate_groups(
            problems=problems,
            num_groups=num_groups,
            max_auxiliary=self.max_auxiliary_groups,
            build_pre_eval_prompt_fn=pre_evaluate_groups_prompt,
            render_prompt_fn=self.render_prompt,
            critic_llm=self.critic_llm,
            temperature=self.verifier_temperature,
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

            # Generate normal solutions
            n_solutions = n_sol_groups * M
            if n_solutions > 0:
                self._generate_solutions(problem, n_solutions, temperature, max_tokens, iteration)

            # Generate auxiliary SQLs
            for group_idx in auxiliary_group_indices:
                aux_type = aux_types.get(group_idx, 'value_check')
                generate_and_execute_auxiliary(
                    problem=problem,
                    prob_idx=prob_idx,
                    n_aux=M,
                    aux_type=aux_type,
                    suggestions=suggestions,
                    iteration=iteration,
                    build_aux_prompt_fn=generate_auxiliary_sql_prompt,
                    render_prompt_fn=self.render_prompt,
                    critic_llm=self.critic_llm,
                    temperature=self.auxiliary_temperature,
                    logger=self.logger,
                )

    def _run_mutation_round(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
        T: int,
        num_groups: int,
    ):
        """Round 1+: Mutation with experience, using strategy from previous Decide."""
        self.logger.step(f"[Round {iteration}] Mutation with Experience")

        prompts = []
        prompt_metadata = []
        auxiliary_tasks = []  # Collect auxiliary generation tasks

        for prob_idx, problem in enumerate(problems):
            if self.skip_evolve_if_consistent and problem.get('is_consistent', False):
                continue

            pool = problem['pool']
            if pool.early_stopped:
                continue

            # Early stop check
            should_skip, skip_reason = self.early_stop_policy.should_stop_problem(pool, K)
            if should_skip:
                problem['early_stop'] = True
                problem['early_stop_reason'] = skip_reason
                pool.mark_early_stop(iteration, skip_reason)
                continue

            # Get scored candidates
            scored_candidates = [c for c in pool.candidates if 'confidence' in c]
            if not scored_candidates:
                continue

            # Get strategy from previous round's Decide
            strategy = problem.get('_next_round_strategy', {}) or {}
            aux_groups = set(strategy.get('auxiliary_groups', []))
            aux_types = strategy.get('auxiliary_types', {})
            suggestions = strategy.get('suggestions', [])

            # Softmax sampling
            consistency_bonuses = compute_consistency_bonuses(pool.candidates, self.consistency_weight)
            groups = softmax_sampling(
                pool.candidates,
                num_groups=num_groups,
                M=M,
                iteration=iteration,
                T=T,
                seed=self.seed,
                consistency_bonuses=consistency_bonuses,
            )

            # Get distributed experience
            experience = pool.get_distributed_experience(iteration, top_k=self.experience_top_k)

            # Build prompts for each group
            for group_idx, group_candidates in enumerate(groups):
                if not group_candidates:
                    continue

                if group_idx in aux_groups:
                    # This group generates auxiliary SQL (based on Decide)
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
                    # Normal mutation
                    prompt = self._build_aggregated_prompt(problem, group_candidates, experience)
                    prompts.append(prompt)
                    prompt_metadata.append({
                        'prob_idx': prob_idx,
                        'base_cands': group_candidates,
                        'group_idx': group_idx,
                        'n_candidates': len(group_candidates),
                    })

        # Generate auxiliary SQLs first (if any)
        if auxiliary_tasks:
            self.logger.info(f"[Auxiliary] Generating {len(auxiliary_tasks)} auxiliary SQL batches")
            for task in auxiliary_tasks:
                generate_and_execute_auxiliary(
                    problem=task['problem'],
                    prob_idx=task['prob_idx'],
                    n_aux=task['n_aux'],
                    aux_type=task['aux_type'],
                    suggestions=task['suggestions'],
                    iteration=task['iteration'],
                    build_aux_prompt_fn=generate_auxiliary_sql_prompt,
                    render_prompt_fn=self.render_prompt,
                    critic_llm=self.critic_llm,
                    temperature=self.auxiliary_temperature,
                    logger=self.logger,
                )

        if not prompts:
            self.logger.info("[Skip] No candidates to mutate")
            return

        # Generate mutations
        sampling_params = SamplingParams(n=M, temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.generate(prompts, sampling_params)

        # Execute and store
        execute_to_pool(
            problems=problems,
            responses_or_outputs=outputs,
            metadata=prompt_metadata,
            source='mutation',
            iteration=iteration,
            extract_sql_fn=extract_sql_from_response,
            execute_batch_fn=self.execute_batch,
            sql_timeout=self.sql_timeout,
            num_workers=self.num_workers,
            exec_logger=self.exec_logger,
        )

    def _generate_solutions(
        self,
        problem: Dict,
        n: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
    ):
        """Generate n solution SQLs for a problem."""
        prompt = problem.get('input_seq', problem.get('orig_prompt', ''))
        rendered = self.render_prompt(prompt)

        sampling_params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.generate([rendered], sampling_params)

        responses = [[o.text for o in outputs[0].outputs]]
        execute_to_pool(
            problems=[problem],
            responses_or_outputs=responses,
            source='elicit',
            iteration=iteration,
            extract_sql_fn=extract_sql_from_response,
            execute_batch_fn=self.execute_batch,
            sql_timeout=self.sql_timeout,
            num_workers=self.num_workers,
            exec_logger=self.exec_logger,
        )

    def _build_aggregated_prompt(
        self,
        problem: Dict,
        candidates: List[Dict],
        experience: List[Dict],
    ) -> str:
        """Build mutation prompt with candidates + experience."""
        question = problem.get('input_seq', problem.get('orig_prompt', ''))
        prompt = aggregated_mutation_adaptive(
            question=question,
            candidates=candidates,
            experience=experience,
        )
        return self.render_prompt(prompt, phase="aggregate")

    def _log_summary(self, problems: List[Dict], iteration: int):
        """Log iteration summary."""
        active = [p for p in problems if not p.get('early_stop', False)]
        valid_sizes = [p['pool'].valid_size for p in active] if active else []
        exp_sizes = [len(p['pool'].experience) for p in active] if active else []
        n_stopped = len(problems) - len(active)

        if active:
            avg_valid = sum(valid_sizes) / len(active)
            avg_exp = sum(exp_sizes) / len(active)
            self.logger.summary(
                f"Round {iteration}: {n_stopped} stopped, "
                f"avg_valid={avg_valid:.1f}, avg_exp={avg_exp:.1f}"
            )
        else:
            self.logger.summary(f"Round {iteration}: ALL stopped")

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print configuration."""
        self.logger.section("Lineage-Evolve Adaptive Configuration:")
        self.logger.info(f"  Model: {self.model_name}")
        self.logger.info(f"  K={K}, M={M}, T={T}, num_groups={K//M}")
        self.logger.info(f"  Temperature: {temperature}")
        self.logger.info(f"  Dual model: {self.use_dual_model}")
        if self.use_dual_model:
            self.logger.info(f"  Critic model: {self.critic_model_name}")
        self.logger.info(f"  Use verifier: {self.use_verifier}")
        self.logger.info(f"  Verifier temperature: {self.verifier_temperature}")
        self.logger.info(f"  Rollout multiplier: {self.rollout_multiplier}")
        self.logger.info(f"  --- Auxiliary SQL ---")
        self.logger.info(f"  Max auxiliary groups: {self.max_auxiliary_groups}")
        self.logger.info(f"  Auxiliary temperature: {self.auxiliary_temperature}")
        self.logger.info(f"  Experience top-k: {self.experience_top_k}")
        self.logger.info(f"  --- Score ---")
        self.logger.info(f"  Gamma: {self.gamma}")
        self.logger.info(f"  Consistency weight: {self.consistency_weight}")
        self.logger.info(f"  --- Early Stop ---")
        self.logger.info(f"  Min active ratio: {self.min_active_ratio}")
        self.logger.info(f"  Debug: {self.debug}")
