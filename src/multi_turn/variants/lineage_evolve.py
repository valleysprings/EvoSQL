"""
Lineage-Based Self-Evolve (Critic-Guided Evolution).

This is the advanced evolution approach that uses LLM-based scoring and
target-directed mutation. Unlike iteration-evolve, this tracks
the full lineage of candidates with critic feedback.

Key Architecture:
- Two unified operators:
  1. Execute: Generate → SQL extraction → Execute → Add to pool
  2. ScoreAndTarget: LLM scoring + mutation target selection (one vLLM call)

Flow:
- Round 0: Elicit → Execute → ScoreAndTarget
- Round 1+: Mutate (using targets from previous round) → Execute → ScoreAndTarget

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
from typing import List, Dict, Any, Optional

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

from multi_turn.prompt import build_elicit_prompt
from multi_turn.prompt.lineage_prompts import (
    aggregated_mutation,
    score_and_target,
    MUTATION_TARGETS,
)
from utils.parser.llm import parse_score_and_target
from multi_turn.base.base_evolve import BaseSelfEvolve
from multi_turn.base.candidate_pool import ProblemState


def _load_config():
    """Load configuration from llm_config.yaml."""
    config_path = os.path.join(os.path.dirname(__file__), '../../config/llm_config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}

_CONFIG = _load_config()


class LineageEvolve(BaseSelfEvolve):
    """
    Lineage-based Self-Evolve with LLM critic scoring.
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
        # Temperature control
        first_round_temperature: float = None,
        # Consistency check
        consistency_threshold: float = None,
        valid_ratio_threshold: float = None,
        skip_evolve_if_consistent: bool = True,
        # Execution
        exec_timeout: float = None,
        # Evolution strategy
        force_evolve: bool = False,
        none_supplement_ratio: float = 0.5,  # Supplement with NONE candidates when target group is small
        max_candidates_per_target: int = 4,  # Max candidates per target group in aggregated prompt
        # Over-sampling strategy
        rollout_multiplier: int = 1,
        # Score decay
        gamma: float = 0.9,
        # Debug mode
        debug: bool = False,
        debug_log_dir: str = 'logs/debug',
        **kwargs
    ):
        """
        Initialize hybrid self-evolve (V3).

        Args:
            model_name: Model path for generator (elicit/mutation)
            critic_model_name: Model path for critic (scoring). If None, uses model_name.
            critic_tp_size: Tensor parallel size for critic model (default 1 for single GPU)
            use_verifier: Use LLM verifier for confidence scoring
            verifier_temperature: Temperature for verifier generation (default from config)
            verifier_max_tokens: Max tokens for verifier response (default from config)
            first_round_temperature: Temperature for round 0 (None = use default)
            consistency_threshold: Min result consistency to skip evolution (default from config)
            valid_ratio_threshold: Min ratio of syntax-valid candidates (default from config)
            skip_evolve_if_consistent: Skip evolution for consistent problems
            exec_timeout: SQL execution timeout (default from config)
            force_evolve: Force evolution even when LLM selects NONE (use GENERAL target)
            none_supplement_ratio: Ratio of NONE candidates to supplement small target groups
            max_candidates_per_target: Max candidates per target group in aggregated prompt
            rollout_multiplier: Generate N*K candidates when valid <= K//2 (default 1 = no over-sampling)
            gamma: Decay factor for temporal score discount (0 < gamma <= 1, default 0.9)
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

        # Load defaults from config
        verifier_cfg = _CONFIG.get('verifier', {})
        consistency_cfg = _CONFIG.get('consistency', {})
        sql_exec_cfg = _CONFIG.get('sql_execution', {})

        self.use_verifier = use_verifier
        self.verifier_temperature = verifier_temperature or verifier_cfg.get('temperature', 0.1)
        self.verifier_max_tokens = verifier_max_tokens or verifier_cfg.get('max_tokens', 1024)
        self.first_round_temperature = first_round_temperature
        self.consistency_threshold = consistency_threshold or consistency_cfg.get('consistency_threshold', 0.9)
        self.valid_ratio_threshold = valid_ratio_threshold or consistency_cfg.get('valid_ratio_threshold', 0.9)
        self.skip_evolve_if_consistent = skip_evolve_if_consistent
        self.exec_timeout = exec_timeout or sql_exec_cfg.get('timeout', 30.0)
        self.force_evolve = force_evolve
        self.none_supplement_ratio = none_supplement_ratio
        self.max_candidates_per_target = max_candidates_per_target
        self.rollout_multiplier = rollout_multiplier
        self.gamma = gamma

        # Debug mode
        self.debug = debug
        self.debug_log_dir = debug_log_dir
        self.debug_config = {}  # Will be set in evolve_loop
        self.debugger = None
        # Debugger initialization is deferred to evolve_loop when we have dataset info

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
        """Add problem-specific fields."""
        return {
            'is_consistent': False,
            'selected_candidates': [],
        }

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

    def _group_candidates_by_target(
        self,
        candidates: List[Dict],
        num_groups: int,
        M: int = 4,  # Target number of candidates per aggregation prompt
        temperature: float = 1.0,  # Softmax temperature for sampling
    ) -> List[List[Dict]]:
        """
        Sample candidates from pool into groups using softmax sampling.

        Sampling from the ENTIRE pool (all history), not just current round.
        Pool already ensures uniqueness - each candidate object is distinct.

        Strategy:
        1. Filter: exclude NONE with confidence=10 (model says correct)
        2. Softmax: convert confidence scores to probabilities
        3. Sample: draw M candidates per group (without replacement)

        Args:
            candidates: All scored candidates from pool (entire history)
            num_groups: Number of mutation groups (K // M)
            M: Candidates per group
            temperature: Softmax temperature (1.0=balanced, <1=prefer high conf)

        Returns:
            List of groups, each group is list of M candidates
        """
        import numpy as np

        # Filter: exclude NONE with confidence=10 (already correct)
        eligible = []
        for cand in candidates:
            targets = cand.get('targets', [])
            if not targets:
                single = cand.get('next_target')
                if single and single != 'NONE':
                    targets = [single]
                elif single == 'NONE' and cand.get('confidence', 0) < 10:
                    targets = ['GENERAL']  # Low-conf NONE still needs mutation

            if targets:
                cand['_targets'] = targets
                eligible.append(cand)

        if not eligible:
            return []

        # Softmax sampling from pool
        groups = []
        remaining = eligible.copy()

        for _ in range(num_groups):
            if len(remaining) < M:
                break  # Not enough candidates left

            # Softmax probabilities with scaling and bias
            # Scale confidence from 0-10 to 0-1, add 0.1 bias for minimum sampling probability
            scores = np.array([c.get('confidence', 0) for c in remaining], dtype=np.float64)
            scores = scores / 10.0 + 0.1  # Scale to 0.1-1.1 range (conf=0 → 0.1, conf=10 → 1.1)
            scores = (scores - scores.max()) / max(temperature, 0.1)  # Subtract max for numerical stability
            probs = np.exp(scores)
            probs = probs / probs.sum()

            # Sample M candidates
            indices = np.random.choice(len(remaining), size=M, replace=False, p=probs)

            # Collect group and remove from pool
            group = [remaining[i] for i in sorted(indices, reverse=True)]
            groups.append(group)

            # Remove sampled (pool ensures no duplicates)
            for i in sorted(indices, reverse=True):
                remaining.pop(i)

        return groups

    def _check_early_stop(self, pool, K: int) -> tuple:
        """
        Check if problem can skip mutation (early stop).

        Stricter conditions for early stopping:
        1. valid candidates (has_result=True) >= K
        2. high confidence (conf=10) candidates > 3K/4
        3. among high confidence candidates, consistent results > 3K/4

        Args:
            pool: ProblemState
            K: Total candidates per iteration

        Returns:
            (should_skip, reason_str)
        """
        from collections import Counter

        threshold = (3 * K) // 4

        # Condition 1: valid candidates (has_result=True) >= K
        valid_cands = pool.get_valid()
        if len(valid_cands) < K:
            return False, f"valid={len(valid_cands)} < K={K}"

        # Condition 2: high confidence (conf=10, has_result=True) > 3K/4
        high_conf_cands = [
            c for c in valid_cands
            if c.get('confidence', 0) == 10
            and c.get('exec_info', {}).get('has_result', False)
        ]
        if len(high_conf_cands) <= threshold:
            return False, f"high_conf={len(high_conf_cands)} <= 3K/4={threshold}"

        # Condition 3: consistent results among high_conf_cands > 3K/4
        result_hashes = [
            c.get('exec_info', {}).get('result_hash')
            for c in high_conf_cands
            if c.get('exec_info', {}).get('result_hash') is not None
        ]

        if not result_hashes:
            return False, "no result_hash available"

        counter = Counter(result_hashes)
        most_common_hash, consistent_count = counter.most_common(1)[0]

        if consistent_count <= threshold:
            return False, f"consistent={consistent_count} <= 3K/4={threshold}"

        return True, f"valid={len(valid_cands)}, high_conf={len(high_conf_cands)}>{threshold}, consistent={consistent_count}>{threshold}"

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

        # Batch execute: collect all (db_path, candidates) pairs
        # Sort by prob_idx to maintain order
        sorted_prob_idxs = sorted(grouped.keys())
        batch_inputs = []  # [(db_path, [raw_texts]), ...]
        items_per_problem = []  # [(prob_idx, items), ...]

        for prob_idx in sorted_prob_idxs:
            items = grouped[prob_idx]
            problem = problems[prob_idx]
            db_path = problem.get('db_path')
            raw_texts = [item[0] for item in items]

            if db_path:
                batch_inputs.append((db_path, raw_texts))
                items_per_problem.append((prob_idx, items))
            else:
                # No db_path, just extract SQL without execution
                problem_pool = problem['pool']
                for raw_text, target in items:
                    sql = self.extract_sql(raw_text)
                    cand = {
                        'sql': sql,
                        'raw_response': raw_text,
                        'exec_info': {'sql': sql},
                        'mutation_target': target,
                        'source': source,
                        'created_iter': iteration,
                    }
                    problem_pool.add(cand)
                    problem.setdefault('all_candidates', []).append(cand)

        if not batch_inputs:
            return 0

        # Execute all at once using base class batch method
        batch_results = self.execute_batch(batch_inputs, timeout=self.exec_timeout)

        # Distribute results back to pools
        total_added = 0
        for (prob_idx, items), exec_infos in zip(items_per_problem, batch_results):
            problem = problems[prob_idx]
            pool = problem['pool']

            for (raw_text, target), exec_info in zip(items, exec_infos):
                sql = exec_info.get('sql', '')
                cand = {
                    'sql': sql,
                    'raw_response': raw_text,
                    'exec_info': exec_info,
                    'mutation_target': target,
                    'source': source,
                    'created_iter': iteration,
                }
                if pool.add(cand):
                    total_added += 1
                problem.setdefault('all_candidates', []).append(cand)

                # Log execution result (--debug)
                self.exec_logger.log_execution(
                    problem_idx=prob_idx,
                    sql=sql,
                    exec_info=exec_info,
                    db_id=problem.get('db_id', ''),
                    iteration=iteration,
                    source=source,
                )

        return total_added

    # ==========================================================================
    # OPERATOR 2: ScoreAndTarget - Combined scoring + target selection
    # ==========================================================================

    def _score_and_select_targets(self, problems: List[Dict]) -> int:
        """
        Unified ScoreAndTarget Operator: Score ALL candidates AND select mutation targets.

        Scores ALL candidates (including syntax errors and empty results).
        The detector uses exec_info to apply rubrics penalties:
        - Syntax Error → SYNTAX max 3
        - Empty Result → SCHEMA max 4

        One vLLM call per candidate that:
        1. Assigns confidence score (0-10) via rubrics
        2. Selects mutation target for next round

        Args:
            problems: List of problem dicts

        Returns:
            Total number of candidates scored
        """
        from vllm import SamplingParams

        # Collect ALL unscored candidates (including syntax errors)
        # Skip early_stopped problems - they already have final candidates
        all_prompts = []
        prompt_to_idx = []  # (prob_idx, cand_idx_in_unscored_list)

        unscored_lists = []
        for prob_idx, problem in enumerate(problems):
            # Skip early_stopped problems
            if problem.get('early_stop', False):
                unscored_lists.append([])
                continue

            # Score ALL candidates - detector will handle errors via rubrics
            unscored = problem['pool'].get_all_unscored()
            unscored_lists.append(unscored)

            for cand_idx, cand in enumerate(unscored):
                sql = cand.get('sql', '')
                exec_status = self.get_status_string(cand.get('exec_info', {}))
                prompt = score_and_target(
                    question=problem['orig_prompt'],
                    sql=sql,
                    exec_status=exec_status
                )
                all_prompts.append(self.render_prompt(prompt, phase="critic"))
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

        # Log vLLM call for debug
        all_responses = [[o.text for o in out.outputs] for out in outputs]
        self.vllm_logger.log_call(
            phase="scoring",
            prompts=all_prompts,
            responses=all_responses,
            sampling_params={'n': 1, 'temperature': self.verifier_temperature, 'max_tokens': self.verifier_max_tokens},
            iteration=0  # scoring happens at iteration 0
        )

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
            cand['issues'] = parsed.get('issues', '')
            # Store detector's reasoning chain (important for aggregation prompt)
            cand['reasoning'] = parsed.get('reasoning', '')
            # Save raw verifier response for debugging
            cand['verifier_raw_response'] = response

        # Update pools with scores (with gamma decay)
        for problem, scored in zip(problems, unscored_lists):
            problem['pool'].update_scores(scored, gamma=self.gamma)

        # Log critic scores (--debug)
        for prob_idx, (problem, scored) in enumerate(zip(problems, unscored_lists)):
            if scored:
                self.critic_logger.log_scores(
                    problem_idx=prob_idx,
                    candidates=scored,
                    iteration=0,  # scoring happens during iteration
                    phase="scoring",
                    db_id=problem.get('db_id', ''),
                    question=problem.get('question', problem.get('orig_prompt', '')),
                )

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
        Run single hybrid evolution iteration.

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
                from multi_turn.debug.on_the_fly import OnTheFlyDebugger, create_eval_func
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
                problem['pool'] = ProblemState()

        # Check for already early_stopped problems (from previous iterations)
        # These should be completely skipped - they already have their final candidates
        n_already_stopped = sum(1 for p in problems if p.get('early_stop', False))
        if n_already_stopped > 0 and iteration > 0:
            print(f"\n[Early Stop] {n_already_stopped}/{len(problems)} problems already stopped (confidence=10 + consistent)")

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
            n_added = self._execute_to_pool(problems, responses, source="elicit", iteration=iteration)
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
                    n_extra = self._execute_to_pool(problems, extra_responses_full, source="overgen", iteration=iteration)
                    print(f"         Added {n_extra} over-gen candidates")
                else:
                    print(f"\n[Skip] Over-gen: All problems have valid_size > {K//2}")

            # Step 4: Score and select targets (unified operator)
            # Score ALL candidates (including syntax errors) - detector uses rubrics
            if self.use_verifier:
                vllm_num = '3' if self.rollout_multiplier > 1 else '2'
                print(f"\n[vLLM #{vllm_num}] ScoreAndTarget: Scoring ALL candidates via rubrics...")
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

            # Step 1: Build mutation prompts using target-grouped aggregation
            mutation_prompts = []
            mutation_metadata = []
            target_counts = {}
            n_skipped_consistent = 0
            n_skipped_early_stop = 0
            n_skipped_empty = 0
            n_none_included = 0
            n_total_candidates_used = 0

            for prob_idx, problem in enumerate(problems):
                # Check legacy is_consistent flag
                if self.skip_evolve_if_consistent and problem.get('is_consistent', False):
                    n_skipped_consistent += 1
                    continue

                pool = problem['pool']
                if pool.size == 0:
                    n_skipped_empty += 1
                    continue

                # Early stop: > K//2 candidates with confidence=10 and same result
                should_skip, skip_reason = self._check_early_stop(pool, K)
                if should_skip:
                    problem['early_stop'] = True
                    problem['early_stop_reason'] = skip_reason
                    n_skipped_early_stop += 1
                    continue

                # Get all scored candidates
                all_scored = [c for c in pool.candidates if 'confidence' in c]

                if not all_scored:
                    n_skipped_empty += 1
                    continue

                # Group candidates into non-overlapping groups
                # Each candidate appears in at most ONE group (no duplicates)
                groups = self._group_candidates_by_target(all_scored, num_groups, M=M)

                for group_idx, selected_cands in enumerate(groups):
                    if not selected_cands:
                        continue

                    # Count statistics - collect all targets from candidates in this group
                    for cand in selected_cands:
                        targets = cand.get('targets', cand.get('_targets', []))
                        if not targets:
                            single = cand.get('next_target', 'GENERAL')
                            targets = [single] if single else ['GENERAL']
                        for t in targets:
                            target_counts[t] = target_counts.get(t, 0) + 1

                    n_total_candidates_used += len(selected_cands)
                    n_none_included += sum(1 for c in selected_cands if c.get('next_target') == 'NONE')

                    # Build aggregated prompt - each candidate has its own targets/analysis/action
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

            # Log statistics
            skip_parts = []
            if n_skipped_early_stop > 0:
                skip_parts.append(f"{n_skipped_early_stop} early_stop (confidence=10)")
            if n_skipped_consistent > 0:
                skip_parts.append(f"{n_skipped_consistent} consistent")
            if n_skipped_empty > 0:
                skip_parts.append(f"{n_skipped_empty} empty")
            if skip_parts:
                print(f"         Skipped: {', '.join(skip_parts)}")

            target_dist = ", ".join(f"{k}:{v}" for k, v in sorted(target_counts.items()))
            print(f"         Target groups: {target_dist}")
            print(f"         Aggregated: {n_total_candidates_used} candidates across {len(mutation_prompts)} prompts")
            if n_none_included > 0:
                print(f"         NONE included: {n_none_included} (for diversity)")

            if not mutation_prompts:
                print("[Skip] No candidates to mutate")
                return problems

            # Step 2: Generate mutations
            print(f"\n[vLLM #1] Mutation: Generating {len(mutation_prompts)} × {M} = {len(mutation_prompts)*M} candidates...")
            from vllm import SamplingParams
            mutation_params = SamplingParams(n=M, temperature=temperature, max_tokens=max_tokens)
            mutation_outputs = self.llm.generate(mutation_prompts, mutation_params)

            # Log vLLM call for debug
            mutation_responses = [[o.text for o in out.outputs] for out in mutation_outputs]
            self.vllm_logger.log_call(
                phase="mutation",
                prompts=mutation_prompts,
                responses=mutation_responses,
                sampling_params={'n': M, 'temperature': temperature, 'max_tokens': max_tokens},
                iteration=iteration
            )

            # Step 3: Execute and add to pool (unified operator)
            print(f"[CPU] Execute: Running SQL and adding mutations to pool...")
            n_mutations = self._execute_to_pool(problems, mutation_outputs, mutation_metadata, source="mutation", iteration=iteration)
            print(f"         Added {n_mutations} mutation candidates")

            # Step 4: Over-gen if needed (skip early_stopped problems)
            if self.rollout_multiplier > 1:
                overgen_prompts = []
                overgen_metadata = []
                for prob_idx, problem in enumerate(problems):
                    # Skip early_stopped problems
                    if problem.get('early_stop', False):
                        continue
                    if problem['pool'].valid_size <= K // 2:
                        best = problem['pool'].get_best_base()
                        if best:
                            prompt = self.build_prompt(problem, iteration, base_candidate=best)
                            overgen_prompts.append(prompt)
                            overgen_metadata.append({'prob_idx': prob_idx})

                if overgen_prompts:
                    extra_K = (self.rollout_multiplier - 1) * K
                    print(f"\n[vLLM #2] Over-gen: {len(overgen_prompts)} problems with valid_size <= {K//2}")
                    print(f"         Generating {extra_K} more candidates each...")
                    extra_params = SamplingParams(n=extra_K, temperature=temperature, max_tokens=max_tokens)
                    extra_outputs = self.llm.generate(overgen_prompts, extra_params)

                    # Log vLLM call for debug
                    overgen_responses = [[o.text for o in out.outputs] for out in extra_outputs]
                    self.vllm_logger.log_call(
                        phase="overgen",
                        prompts=overgen_prompts,
                        responses=overgen_responses,
                        sampling_params={'n': extra_K, 'temperature': temperature, 'max_tokens': max_tokens},
                        iteration=iteration
                    )

                    print(f"[CPU] Execute: Running SQL for over-gen candidates...")
                    n_extra = self._execute_to_pool(problems, extra_outputs, overgen_metadata, source="overgen", iteration=iteration)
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

            # Step 6: Update top_k (skip early_stopped - they keep their candidates)
            for problem in problems:
                if problem.get('early_stop', False):
                    continue  # Keep existing top_k_candidates
                problem['pool'].mark_invalid_zero()
                problem['top_k_candidates'] = problem['pool'].get_top_k_valid(K)
                problem['n_valid'] = problem['pool'].valid_size

            # Summary
            active_problems = [p for p in problems if not p.get('early_stop', False)]
            n_early_stopped = len(problems) - len(active_problems)
            total_valid = sum(p['pool'].valid_size for p in active_problems) if active_problems else 0
            print(f"\n{'─'*40}")
            if n_early_stopped > 0:
                print(f"Round {iteration} Summary: {n_early_stopped}/{len(problems)} early_stopped, active avg valid = {total_valid/len(active_problems):.1f}" if active_problems else f"Round {iteration} Summary: ALL {len(problems)} problems early_stopped")
            else:
                print(f"Round {iteration} Summary: avg valid in pool = {total_valid/len(problems):.1f}")

            # Finalize on last iteration
            if iteration == T - 1:
                self._finalize_top_k(problems, K, M, iteration)

                # Print debug summary at the end
                if self.debugger:
                    self.debugger.print_summary()

        # Recompute all confidences with updated current_iter (gamma decay)
        for problem in problems:
            pool = problem['pool']
            pool.current_iter = max(pool.current_iter, iteration)
            pool.recompute_all_confidences(gamma=self.gamma)

        return problems

    def _finalize_top_k(
        self,
        problems: List[Dict],
        K: int,
        M: int,
        iteration: int
    ):
        """
        Final round: Select top-K from candidates with created_iter <= iteration.

        IMPORTANT: Uses get_top_k_by_iter to ensure proper timestamp filtering.
        When evaluating at T=t, only candidates with created_iter <= t are considered.
        """
        print(f"\n=== Final Round (iteration {iteration}) - Selecting top-K from pool (created_iter <= {iteration}) ===")

        for prob_idx, problem in enumerate(problems):
            pool = problem['pool']
            # Use get_top_k_by_iter to filter by timestamp with on-the-fly confidence computation
            top_k = pool.get_top_k_by_iter(iteration, K, valid_only=True, gamma=self.gamma)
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

        Override base class to use pool-based storage with timestamp filtering.

        Args:
            problem: Problem dict with 'pool' or 'top_k_candidates'

        Returns:
            List of final candidates
        """
        # First check for top_k_candidates (set by _finalize_top_k)
        if 'top_k_candidates' in problem:
            return problem['top_k_candidates']

        # Fallback to pool with timestamp filtering
        if 'pool' in problem:
            pool = problem['pool']
            # Use current_iter to filter candidates by timestamp
            # Pass gamma for on-the-fly confidence computation
            return pool.get_top_k_by_iter(pool.current_iter, 16, valid_only=True, gamma=self.gamma)

        # Last fallback to base class behavior
        return super().get_final_candidates(problem)

    def print_config(self, K: int, M: int, T: int, temperature: float, max_tokens: int):
        """Print lineage-evolve configuration."""
        print(f"\n{'='*60}")
        print(f"Lineage-Based Self-Evolve (Critic-Guided) Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  K (candidates per iteration): {K}")
        print(f"  M (selected for next): {M}")
        print(f"  T (total iterations): {T}")
        print(f"  Temperature: {temperature}")
        if self.first_round_temperature is not None:
            print(f"  First round temperature: {self.first_round_temperature}")
        print(f"  Use verifier: {self.use_verifier}")
        print(f"  Verifier max_tokens: {self.verifier_max_tokens}")
        print(f"  Skip evolve if consistent: {self.skip_evolve_if_consistent}")
        print(f"  Consistency threshold: {self.consistency_threshold}")
        print(f"  Force evolve: {self.force_evolve}")
        print(f"  Rollout multiplier: {self.rollout_multiplier}")
        print(f"  --- Aggregated Evolution ---")
        print(f"  NONE supplement ratio: {self.none_supplement_ratio}")
        print(f"  Max candidates per target: {self.max_candidates_per_target}")
        print(f"  Debug mode: {self.debug}")
        print(f"{'='*60}\n")
