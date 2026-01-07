"""
Lineage-Based Self-Evolve (Critic-Guided Evolution).

This is the advanced evolution approach that uses LLM-based scoring and
target-directed mutation. Unlike iteration-evolve, this tracks
the full lineage of candidates with critic feedback.

Key Architecture:
- Two unified operators:
  1. Execute: Generate → SQL extraction → Execute → Add to pool
  2. Critic: LLM scoring + mutation target selection (one vLLM call)

Flow:
- Round 0: Elicit → Execute → Critic
- Round 1+: Mutate (using targets from previous round) → Execute → Critic
"""

import os
import sys
import yaml
import random
from typing import List, Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from prompt import build_elicit_prompt
from prompt.lineage_prompts import aggregated_mutation, score_and_target
from base.base_evolve import BaseSelfEvolve
from memory.pool import ProblemState
from memory.selection import softmax_sampling
from memory.score import compute_consistency_bonuses
from memory.executor import execute_to_pool
from base.early_stop import EarlyStopPolicy
from op import critic, run_overgen
from utils.parser.llm import extract_sql_from_response


def _load_config():
    """Load configuration from llm_config.yaml."""
    config_path = os.path.join(os.path.dirname(__file__), '../../config/llm_config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


_CONFIG = _load_config()


class LineageEvolve(BaseSelfEvolve):
    """Lineage-based Self-Evolve with LLM critic scoring."""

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
        # Consistency check
        consistency_threshold: float = None,
        valid_ratio_threshold: float = None,
        skip_evolve_if_consistent: bool = True,
        # Evolution strategy
        force_evolve: bool = False,
        none_supplement_ratio: float = 0.5,
        max_candidates_per_target: int = 4,
        # Over-sampling
        rollout_multiplier: int = 1,
        # Score computation
        gamma: float = 0.9,
        consistency_weight: float = 0.6,
        # Global early stop
        min_active_ratio: float = 0.1,
        # Verification SQL
        use_verification: bool = False,
        verification_top_k: int = 4,
        verification_temperature: float = 0.3,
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

        # Verification SQL settings
        self.use_verification = use_verification
        self.verification_top_k = verification_top_k
        self.verification_temperature = verification_temperature

        # Load defaults from config
        critic_cfg = _CONFIG.get('critic', {})
        consistency_cfg = _CONFIG.get('consistency', {})

        self.use_verifier = use_verifier
        self.verifier_temperature = verifier_temperature or critic_cfg.get('temperature', 0.8)
        self.verifier_max_tokens = verifier_max_tokens or critic_cfg.get('max_tokens', 1024)
        self.consistency_threshold = consistency_threshold or consistency_cfg.get('consistency_threshold', 0.9)
        self.valid_ratio_threshold = valid_ratio_threshold or consistency_cfg.get('valid_ratio_threshold', 0.9)
        self.skip_evolve_if_consistent = skip_evolve_if_consistent
        self.force_evolve = force_evolve
        self.none_supplement_ratio = none_supplement_ratio
        self.max_candidates_per_target = max_candidates_per_target
        self.rollout_multiplier = rollout_multiplier
        self.gamma = gamma
        self.consistency_weight = consistency_weight
        self.min_active_ratio = min_active_ratio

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

    def get_extra_problem_fields(self, row: Dict) -> Dict:
        return {'is_consistent': False, 'selected_candidates': []}

    def select_candidates(self, candidates: List[Dict], M: int, **kwargs) -> List[Dict]:
        """Select top M candidates by confidence."""
        valid = [c for c in candidates if c.get('exec_success', False)]
        if not valid:
            valid = candidates

        scored = [c for c in valid if 'confidence' in c]
        if scored:
            scored.sort(key=lambda x: x.get('confidence', 0), reverse=True)
            return scored[:M]
        return valid[:M]

    def build_prompt(self, problem: Dict, iteration: int, base_candidate: Optional[Dict] = None, **kwargs) -> str:
        """Build prompt based on iteration."""
        question = problem['orig_prompt']

        if iteration == 0:
            prompt = build_elicit_prompt(question)
            phase = "elicit"
        else:
            candidates = [base_candidate] if base_candidate else []
            prompt = aggregated_mutation(question, candidates)
            phase = "aggregate"

        return self.render_prompt(prompt, phase=phase)

    def _build_aggregated_prompt(self, problem: Dict, candidates: List[Dict], iteration: int) -> str:
        """Build aggregated mutation prompt for a group of candidates."""
        question = problem['orig_prompt']
        prompt = aggregated_mutation(question=question, candidates=candidates)
        return self.render_prompt(prompt, phase="aggregate")

    def _build_mutation_prompts(self, problems: List[Dict], K: int, M: int, T: int, iteration: int) -> tuple:
        """Build mutation prompts for Round 1+."""
        num_groups = K // M
        prompts = []
        metadata = []

        for prob_idx, problem in enumerate(problems):
            if self.skip_evolve_if_consistent and problem.get('is_consistent', False):
                continue

            pool = problem['pool']
            if pool.size == 0:
                continue

            # Early stop check
            should_skip, skip_reason = self.early_stop_policy.should_stop_problem(pool, K)
            if should_skip:
                problem['early_stop'] = True
                problem['early_stop_reason'] = skip_reason
                pool.mark_early_stop(iteration, skip_reason)
                continue

            all_scored = [c for c in pool.candidates if 'confidence' in c]
            if not all_scored:
                continue

            # Group candidates for mutation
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
        """Run single evolution iteration."""
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)

        # Initialize pools
        for problem in problems:
            if 'pool' not in problem:
                problem['pool'] = ProblemState()

        n_stopped = sum(1 for p in problems if p.get('early_stop', False))
        if n_stopped > 0 and iteration > 0:
            self.logger.info(f"[Early Stop] {n_stopped}/{len(problems)} already stopped")

        self.logger.section(f"Iteration {iteration}/{T-1}")

        # ===== Generator Phase =====
        if iteration == 0:
            self.logger.info(f"=== Round 0: Elicit ===")
            prompts = [self.build_prompt(p, 0) for p in problems]
            responses = self.generate_candidates(prompts, K, temperature, max_tokens)
            execute_to_pool(
                problems=problems,
                responses_or_outputs=responses,
                source="elicit",
                iteration=iteration,
                extract_sql_fn=extract_sql_from_response,
                execute_batch_fn=self.execute_batch,
                sql_timeout=self.sql_timeout,
                num_workers=self.num_workers,
                exec_logger=self.exec_logger,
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
            execute_to_pool(
                problems=problems,
                responses_or_outputs=outputs,
                metadata=metadata,
                source="mutation",
                iteration=iteration,
                extract_sql_fn=extract_sql_from_response,
                execute_batch_fn=self.execute_batch,
                sql_timeout=self.sql_timeout,
                num_workers=self.num_workers,
                exec_logger=self.exec_logger,
            )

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

        # ===== Critic Phase =====
        if self.use_verifier:
            self.logger.step(f"[vLLM] Critic: Scoring candidates...")
            self.time_logger.start('critic')
            critic(
                problems=problems,
                build_score_prompt_fn=score_and_target,
                render_prompt_fn=self.render_prompt,
                get_status_string_fn=self.get_status_string,
                critic_llm=self.critic_llm,
                verifier_temperature=self.verifier_temperature,
                verifier_max_tokens=self.verifier_max_tokens,
                gamma=self.gamma,
                consistency_weight=self.consistency_weight,
                use_verification=self.use_verification,
                execute_batch_fn=self.execute_batch,
                logger=self.logger,
                time_logger=self.time_logger,
                vllm_logger=self.vllm_logger,
                critic_logger=self.critic_logger,
            )
            self.time_logger.stop('critic', {'phase': 'critic', 'iteration': iteration})
        else:
            self.logger.info(f"[Skip] Critic: use_verifier=False")

        # Update pool state
        for problem in problems:
            if problem.get('early_stop', False):
                continue
            problem['pool'].mark_invalid_zero()
            problem['top_k_candidates'] = problem['pool'].get_top_k(K)
            problem['n_valid'] = problem['pool'].valid_size

        # ===== Summary =====
        active = [p for p in problems if not p.get('early_stop', False)]
        valid_sizes = [p['pool'].valid_size for p in active] if active else []
        total_valid = sum(valid_sizes) if valid_sizes else 0
        min_valid = min(valid_sizes) if valid_sizes else 0
        max_valid = max(valid_sizes) if valid_sizes else 0
        n_stopped = len(problems) - len(active)

        if n_stopped > 0:
            if active:
                self.logger.summary(f"Round {iteration}: {n_stopped} stopped, avg valid = {total_valid/len(active):.1f}, min = {min_valid}, max = {max_valid}")
            else:
                self.logger.summary(f"Round {iteration}: ALL stopped")
        else:
            self.logger.summary(f"Round {iteration}: avg valid = {total_valid/len(problems):.1f}, min = {min_valid}, max = {max_valid}")

        # ===== Finalize =====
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

        for problem in problems:
            problem['pool'].current_iter = max(problem['pool'].current_iter, iteration)

        return problems

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print configuration."""
        self.logger.section("Lineage-Based Self-Evolve Configuration:")
        self.logger.info(f"  Model: {self.model_name}")
        self.logger.info(f"  K={K}, M={M}, T={T}")
        self.logger.info(f"  Temperature: {temperature}")
        self.logger.info(f"  Use verifier: {self.use_verifier}")
        self.logger.info(f"  Verifier max_tokens: {self.verifier_max_tokens}")
        self.logger.info(f"  Skip evolve if consistent: {self.skip_evolve_if_consistent}")
        self.logger.info(f"  Consistency threshold: {self.consistency_threshold}")
        self.logger.info(f"  Force evolve: {self.force_evolve}")
        self.logger.info(f"  Rollout multiplier: {self.rollout_multiplier}")
        self.logger.info(f"  --- Score ---")
        self.logger.info(f"  Gamma: {self.gamma}")
        self.logger.info(f"  Consistency weight: {self.consistency_weight}")
        self.logger.info(f"  --- Early Stop ---")
        self.logger.info(f"  Min active ratio: {self.min_active_ratio}")
        self.logger.info(f"  --- Verification ---")
        self.logger.info(f"  Use verification: {self.use_verification}")
        if self.use_verification:
            self.logger.info(f"  Verification top-K: {self.verification_top_k}")
        self.logger.info(f"  Debug: {self.debug}")
