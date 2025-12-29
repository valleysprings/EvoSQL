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

Key Differences from Iteration-Evolve:
- Uses LLM critic for confidence scoring (0-10 scale)
- Target-directed mutation (SELECT, WHERE, JOIN, etc.)
- Maintains full candidate lineage with scores
- Supports early stopping for high-confidence consistent results

ProblemState Integration:
- All candidates stored with created_iter (earliest timestamp)
- Deduplication preserves earliest timestamp
- Evaluation at time t only sees candidates with created_iter <= t
"""

import os
import sys
import yaml
import random
from typing import List, Dict, Optional

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

# ============================================================================
# CONFIDENCE SCORING WEIGHTS
# ============================================================================
# Weights for computing confidence score from rubric scores
# Logic and completeness matter more than syntax/schema for answer quality
CONFIDENCE_WEIGHTS = {
    'syntax': 0.15,       # SQLite syntax correctness
    'schema': 0.15,       # Table/column usage correctness
    'logic': 0.40,        # Query logic and question answering
    'completeness': 0.30, # Completeness of answer
}

# Validate weights sum to 1.0
assert abs(sum(CONFIDENCE_WEIGHTS.values()) - 1.0) < 1e-6, \
    f"Confidence weights must sum to 1.0, got {sum(CONFIDENCE_WEIGHTS.values())}"

from multi_turn.prompt import build_elicit_prompt  # Elicit prompt: initial SQL generation (Round 0)
from multi_turn.prompt.lineage_prompts import (
    aggregated_mutation,  # Aggregate prompt: mutation with multiple candidates (Round 1+)
    score_and_target,     # Critic prompt: LLM scoring + target selection
)
from multi_turn.base.base_evolve import BaseSelfEvolve
from multi_turn.base.candidate_pool import ProblemState
from multi_turn.base.early_stop import EarlyStopPolicy
from multi_turn.base.batched_evolve_pipeline import PipelineMixin
from multi_turn.base.candidate_executor import execute_to_pool
from multi_turn.op import critic, run_overgen


def _load_config():
    """Load configuration from llm_config.yaml."""
    config_path = os.path.join(os.path.dirname(__file__), '../../config/llm_config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}

_CONFIG = _load_config()


class LineageEvolve(BaseSelfEvolve, PipelineMixin):
    """
    Lineage-based Self-Evolve with LLM critic scoring.

    Inherits from:
    - BaseSelfEvolve: Core evolution logic
    - PipelineMixin: Mini-batch pipeline for CPU-GPU overlap
    """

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
        none_supplement_ratio: float = 0.5,  # Supplement with NONE candidates when target group is small
        max_candidates_per_target: int = 4,  # Max candidates per target group in aggregated prompt
        # Over-sampling strategy
        rollout_multiplier: int = 1,
        # Score computation
        gamma: float = 0.9,
        consistency_weight: float = 0.6,  # Bonus for result consistency (increased from 0.5)
        # Mini-batch pipeline
        batch_size: int = -1,  # -1 = all at once (original), >0 = mini-batch pipeline
        min_active_ratio: float = 0.1,  # Skip mutation if active problems ratio < threshold
        # Verification SQL (auxiliary SQL for multi-hop reasoning)
        use_verification: bool = False,  # Generate auxiliary verification SQLs
        verification_top_k: int = 4,  # Number of top candidates to verify
        verification_temperature: float = 0.3,  # Temperature for verification generation
        # Debug mode
        debug: bool = False,
        debug_log_dir: str = 'logs/debug',
        **kwargs
    ):
        """
        Initialize lineage self-evolve.

        Args:
            model_name: Model path for generator (elicit/mutation)
            critic_model_name: Model path for critic (scoring). If None, uses model_name.
            critic_tp_size: Tensor parallel size for critic model (default 1 for single GPU)
            use_verifier: Use LLM verifier for confidence scoring
            verifier_temperature: Temperature for verifier generation (default from config)
            verifier_max_tokens: Max tokens for verifier response (default from config)
            consistency_threshold: Min result consistency to skip evolution (default from config)
            valid_ratio_threshold: Min ratio of syntax-valid candidates (default from config)
            skip_evolve_if_consistent: Skip evolution for consistent problems
            force_evolve: Force evolution even when LLM selects NONE (use GENERAL target)
            none_supplement_ratio: Ratio of NONE candidates to supplement small target groups
            max_candidates_per_target: Max candidates per target group in aggregated prompt
            rollout_multiplier: Generate N*K candidates when valid <= K//2 (default 1 = no over-sampling)
            gamma: Decay factor for temporal score discount (0 < gamma <= 1, default 0.9)
            consistency_weight: Bonus weight for result consistency (default 0.5)
            batch_size: Mini-batch size for pipeline (-1 = all at once, >0 = mini-batch)
            min_active_ratio: Skip mutation if active problems ratio < threshold (default 0.1)
            use_verification: Generate auxiliary verification SQLs for multi-hop reasoning
            verification_top_k: Number of top candidates to verify per problem (default 4)
            verification_temperature: Temperature for verification SQL generation (default 0.3)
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

        # Verification SQL settings
        self.use_verification = use_verification
        self.verification_top_k = verification_top_k
        self.verification_temperature = verification_temperature
        # Cache for verification results (shared across rounds)
        self._verification_cache = {}  # sql_hash -> verification results

        # Load defaults from config
        verifier_cfg = _CONFIG.get('verifier', {})
        consistency_cfg = _CONFIG.get('consistency', {})

        self.use_verifier = use_verifier
        self.verifier_temperature = verifier_temperature or verifier_cfg.get('temperature', 0.1)
        self.verifier_max_tokens = verifier_max_tokens or verifier_cfg.get('max_tokens', 1024)
        self.consistency_threshold = consistency_threshold or consistency_cfg.get('consistency_threshold', 0.9)
        self.valid_ratio_threshold = valid_ratio_threshold or consistency_cfg.get('valid_ratio_threshold', 0.9)
        self.skip_evolve_if_consistent = skip_evolve_if_consistent
        self.force_evolve = force_evolve
        self.none_supplement_ratio = none_supplement_ratio
        self.max_candidates_per_target = max_candidates_per_target
        self.rollout_multiplier = rollout_multiplier
        self.gamma = gamma
        self.consistency_weight = consistency_weight
        self.batch_size = batch_size
        self.min_active_ratio = min_active_ratio

        # Debug mode
        self.debug = debug
        self.debug_log_dir = debug_log_dir
        self.debug_config = {}

        # Early stop policy (unified 3-level stopping)
        self.early_stop_policy = EarlyStopPolicy(
            # Level 1: Candidate
            candidate_conf_threshold=10.0,
            candidate_stop_on_none=True,
            # Level 2: Problem (relaxed from original 3K/4 threshold)
            problem_enabled=True,
            problem_conf_threshold=10.0,  # Original used conf=10
            problem_consistency_ratio=0.75,  # Original used 3K/4
            problem_min_valid_ratio=1.0,  # Original required valid >= K
            # Level 3: Global
            global_active_ratio=min_active_ratio,
        )

    def setup(self):
        """Initialize model(s) and tokenizer(s)."""
        from transformers import AutoTokenizer
        from multi_turn.config import create_llm

        # Load main tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            local_files_only=True
        )

        # Load generator model
        self.logger.info(f"Loading generator model: {self.model_name}")
        import torch
        n_gpus = torch.cuda.device_count()
        self.logger.info(f"Detected {n_gpus} GPUs for model loading")

        if self.use_dual_model and n_gpus >= 2:
            # Dual model with 2+ GPUs: each model uses separate GPU
            torch.cuda.set_device(0)
            self.llm = create_llm(
                model_name=self.model_name,
                tp_size=self.tp_size,
                dtype=self.dtype,
                seed=self.seed
            )
            self.logger.info(f"Dual model: generator on GPU 0-{self.tp_size-1}, critic on GPU {self.tp_size}-{self.tp_size+self.critic_tp_size-1}")
        elif self.use_dual_model:
            # Dual model with 1 GPU: share memory
            self.llm = create_llm(
                model_name=self.model_name,
                tp_size=self.tp_size,
                dtype=self.dtype,
                seed=self.seed,
                gpu_memory_utilization=0.45,
            )
            self.logger.info(f"Dual model: sharing single GPU")
        else:
            # Single model
            self.llm = create_llm(
                model_name=self.model_name,
                tp_size=self.tp_size,
                dtype=self.dtype,
                seed=self.seed
            )
            self.logger.info(f"Single model for both generation and scoring")

        # Load critic model if different
        if self.use_dual_model:
            self.logger.info(f"Loading critic model: {self.critic_model_name} (tp_size={self.critic_tp_size})")
            if n_gpus >= 2:
                critic_gpu = self.tp_size  # Critic starts after generator's GPUs
                torch.cuda.set_device(critic_gpu)
                self.critic_llm = create_llm(
                    model_name=self.critic_model_name,
                    tp_size=self.critic_tp_size,
                    dtype=self.dtype,
                    seed=self.seed
                )
                self.logger.info(f"Dual model: generator on GPU 0-{self.tp_size-1}, critic on GPU {critic_gpu}-{critic_gpu+self.critic_tp_size-1}")
            else:
                self.critic_llm = create_llm(
                    model_name=self.critic_model_name,
                    tp_size=self.critic_tp_size,
                    dtype=self.dtype,
                    seed=self.seed,
                    gpu_memory_utilization=0.45,
                )
                self.logger.info(f"Dual model: sharing single GPU")
        else:
            # Use same model for both
            self.critic_llm = self.llm
            if self.critic_model_name:
                self.logger.info(f"Using single model for both generation and scoring")

    def get_extra_problem_fields(self, row: Dict) -> Dict:
        """Add problem-specific fields."""
        return {
            'is_consistent': False,
            'selected_candidates': [],
        }

    def select_candidates(
        self,
        candidates: List[Dict],
        M: int,
        **kwargs
    ) -> List[Dict]:
        """
        Select top M candidates based on confidence score.

        Args:
            candidates: All candidates with execution info
            M: Number to select

        Returns:
            Selected candidates sorted by confidence (descending)
        """
        # Filter valid candidates (executed successfully)
        valid = [c for c in candidates if c.get('exec_success', False)]
        if not valid:
            valid = candidates  # Fallback to all if none valid

        # Sort by confidence score (descending)
        scored = [c for c in valid if 'confidence' in c]
        if scored:
            scored.sort(key=lambda x: x.get('confidence', 0), reverse=True)
            return scored[:M]

        # Fallback: random selection if no scores
        return valid[:M]

    def build_prompt(
        self,
        problem: Dict,
        iteration: int,
        base_candidate: Optional[Dict] = None,
        **kwargs
    ) -> str:
        """
        Build prompt based on iteration.

        Used for:
        - Round 0: elicit prompt (initial generation)
        - Round 1+ fallback: single-candidate mutation (wraps aggregated_mutation with M=1)

        For aggregated mutation (default), use _build_aggregated_prompt instead.

        Args:
            problem: Problem dict
            iteration: Current iteration
            base_candidate: Base candidate for mutation

        Returns:
            Formatted prompt
        """
        question = problem['orig_prompt']

        if iteration == 0:
            # First iteration: elicit prompt
            prompt = build_elicit_prompt(question)
            phase = "elicit"
        else:
            # Mutation prompt - wrap single candidate in aggregated format
            candidates = [base_candidate] if base_candidate else []
            prompt = aggregated_mutation(question, candidates)
            phase = "aggregate"

        return self.render_prompt(prompt, phase=phase)

    def _build_aggregated_prompt(
        self,
        problem: Dict,
        candidates: List[Dict],
        iteration: int,
    ) -> str:
        """
        Build aggregated mutation prompt for a group of candidates.

        Each candidate has its own targets, analysis, and action from critic.

        Args:
            problem: Problem dict
            candidates: List of candidates (each with targets/reasoning/issues)
            iteration: Current iteration

        Returns:
            Formatted prompt string
        """
        question = problem['orig_prompt']

        prompt = aggregated_mutation(
            question=question,
            candidates=candidates,
        )

        return self.render_prompt(prompt, phase="aggregate")

    # ==========================================================================
    # OPERATOR 1: Execute - Unified execution and pool management
    # ==========================================================================

    def _execute_to_pool(
        self,
        problems: List[Dict],
        responses_or_outputs,
        metadata: List[Dict] = None,
        source: str = "elicit",
        iteration: int = 0,
        thread_lock=None,
    ) -> int:
        """Wrapper for execute_to_pool operator."""
        return execute_to_pool(
            problems=problems,
            responses_or_outputs=responses_or_outputs,
            metadata=metadata,
            source=source,
            iteration=iteration,
            extract_sql_fn=self.extract_sql,
            execute_batch_fn=self.execute_batch,
            sql_timeout=self.sql_timeout,
            num_workers=self.num_workers,
            exec_logger=self.exec_logger,
            thread_lock=thread_lock,
        )

    # ==========================================================================
    # OPERATOR 2: Critic - Combined scoring + target selection
    # ==========================================================================

    def _critic(self, problems: List[Dict]) -> int:
        """Wrapper for critic operator."""
        return critic(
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

    # ==========================================================================
    # Helper methods for run_iteration
    # ==========================================================================

    def _run_critic_and_update(self, problems: List[Dict], K: int, iteration: int):
        """Run critic and update pool state."""
        if self.use_verifier:
            self.logger.step(f"[vLLM] Critic: Scoring candidates...")
            self.time_logger.start('critic')
            self._critic(problems)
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

    def _build_mutation_prompts(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        T: int,
        iteration: int,
    ) -> tuple:
        """
        Build mutation prompts for Round 1+.

        Returns:
            (prompts, metadata) or ([], []) if no prompts to generate
        """
        num_groups = K // M
        mutation_prompts = []
        mutation_metadata = []

        for prob_idx, problem in enumerate(problems):
            # Skip consistent problems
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
                continue

            # Get scored candidates
            all_scored = [c for c in pool.candidates if 'confidence' in c]
            if not all_scored:
                continue

            # Group candidates for mutation
            groups = pool.group_candidates_for_mutation(
                num_groups=num_groups,
                M=M,
                iteration=iteration,
                T=T,
                seed=self.seed,
                use_consistency_bonus=True,
                consistency_weight=self.consistency_weight
            )

            for group_idx, selected_cands in enumerate(groups):
                if not selected_cands:
                    continue

                prompt = self._build_aggregated_prompt(
                    problem=problem,
                    candidates=selected_cands,
                    iteration=iteration,
                )
                mutation_prompts.append(prompt)
                mutation_metadata.append({
                    'prob_idx': prob_idx,
                    'base_cands': selected_cands,
                    'group_idx': group_idx,
                    'n_candidates': len(selected_cands),
                })

        return mutation_prompts, mutation_metadata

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
        Run single evolution iteration.

        Flow:
        - Round 0: Elicit → Execute → Critic
        - Round 1+: Aggregation → Execute → Critic
        """
        T = kwargs.get('T', 5)
        seed = kwargs.get('seed', self.seed) + iteration
        random.seed(seed)

        # Initialize pools
        for problem in problems:
            if 'pool' not in problem:
                problem['pool'] = ProblemState()

        # Log early stopped count
        n_stopped = sum(1 for p in problems if p.get('early_stop', False))
        if n_stopped > 0 and iteration > 0:
            self.logger.info(f"[Early Stop] {n_stopped}/{len(problems)} already stopped")

        self.logger.section(f"Iteration {iteration}/{T-1}")

        # ===== Generator Phase =====
        if iteration == 0:
            # Round 0: Elicit
            self.logger.info(f"=== Round 0: Elicit ===")
            prompts = [self.build_prompt(p, 0) for p in problems]
            responses = self.generate_candidates(prompts, K, temperature, max_tokens)
            self._execute_to_pool(problems, responses, source="elicit", iteration=iteration)
        else:
            # Round 1+: Aggregation
            self.logger.info(f"=== Round {iteration}: Mutation ===")
            prompts, metadata = self._build_mutation_prompts(problems, K, M, T, iteration)

            if not prompts:
                self.logger.info("[Skip] No candidates to mutate")
                return problems

            # Generate mutations
            from vllm import SamplingParams
            params = SamplingParams(n=M, temperature=temperature, max_tokens=max_tokens)
            outputs = self.llm.generate(prompts, params)
            self._execute_to_pool(problems, outputs, metadata, source="mutation", iteration=iteration)

        # ===== Over-gen Phase =====
        run_overgen(
            problems, K, self.rollout_multiplier,
            self.generate_candidates, self._execute_to_pool,
            self.build_prompt, temperature, max_tokens, iteration,
            logger=self.logger
        )

        # ===== Critic Phase =====
        self._run_critic_and_update(problems, K, iteration)

        # ===== Summary =====
        active = [p for p in problems if not p.get('early_stop', False)]
        valid_sizes = [p['pool'].valid_size for p in active] if active else []
        total_valid = sum(valid_sizes) if valid_sizes else 0
        min_valid = min(valid_sizes) if valid_sizes else 0
        max_valid = max(valid_sizes) if valid_sizes else 0
        n_stopped = len(problems) - len(active)
        if n_stopped > 0:
            self.logger.summary(f"Round {iteration}: {n_stopped} stopped, avg valid = {total_valid/len(active):.1f}, min = {min_valid}, max = {max_valid}" if active else f"Round {iteration}: ALL stopped")
        else:
            self.logger.summary(f"Round {iteration}: avg valid = {total_valid/len(problems):.1f}, min = {min_valid}, max = {max_valid}")

        # ===== Finalize (last iteration or global termination) =====
        should_terminate, reason = self.early_stop_policy.should_terminate_global(problems, iteration, T)
        if iteration == T - 1 or should_terminate:
            if should_terminate:
                self.logger.info(f"[TERMINATE] {reason}")
                for p in problems:
                    p['_evolve_terminated'] = True
            self.early_stop_policy.finalize_problems(
                problems, K, M, iteration,
                self.gamma, self.consistency_weight, self.seed
            )

        # Update current_iter for timestamp tracking
        for problem in problems:
            problem['pool'].current_iter = max(problem['pool'].current_iter, iteration)

        return problems

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print lineage-evolve configuration."""
        self.logger.section("Lineage-Based Self-Evolve (Critic-Guided) Configuration:")
        self.logger.info(f"  Model: {self.model_name}")
        self.logger.info(f"  K (candidates per iteration): {K}")
        self.logger.info(f"  M (selected for next): {M}")
        self.logger.info(f"  T (total iterations): {T}")
        self.logger.info(f"  Temperature: {temperature}")
        self.logger.info(f"  Use verifier: {self.use_verifier}")
        self.logger.info(f"  Verifier max_tokens: {self.verifier_max_tokens}")
        self.logger.info(f"  Skip evolve if consistent: {self.skip_evolve_if_consistent}")
        self.logger.info(f"  Consistency threshold: {self.consistency_threshold}")
        self.logger.info(f"  Force evolve: {self.force_evolve}")
        self.logger.info(f"  Rollout multiplier: {self.rollout_multiplier}")
        self.logger.info(f"  --- Score Computation ---")
        self.logger.info(f"  Gamma (temporal decay): {self.gamma}")
        self.logger.info(f"  Consistency weight: {self.consistency_weight}")
        self.logger.info(f"  --- Aggregated Evolution ---")
        self.logger.info(f"  NONE supplement ratio: {self.none_supplement_ratio}")
        self.logger.info(f"  Max candidates per target: {self.max_candidates_per_target}")
        self.logger.info(f"  --- Pipeline ---")
        if self.batch_size > 0:
            self.logger.info(f"  Batch size: {self.batch_size} (mini-batch pipeline enabled)")
        else:
            self.logger.info(f"  Batch size: {self.batch_size} (full sync, no pipeline)")
        self.logger.info(f"  Min active ratio: {self.min_active_ratio} (skip mutation if below)")
        self.logger.info(f"  --- Verification SQL (Multi-hop) ---")
        self.logger.info(f"  Use verification: {self.use_verification}")
        if self.use_verification:
            self.logger.info(f"  Verification top-K: {self.verification_top_k}")
            self.logger.info(f"  Verification temperature: {self.verification_temperature}")
        self.logger.info(f"  Debug mode: {self.debug}")
        self.logger.info(f"  Verbose mode: {self.verbose}")
