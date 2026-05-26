"""
Data Structures for TTS² Self-Evolve Framework.

This module defines the core data structures used throughout the codebase:
- Candidate: SQL candidate with execution info and scoring
- Problem: Problem instance with metadata and state
- Pool: Per-problem candidate pool management

All structures use dataclasses for clear field definitions and type safety.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple


@dataclass
class Candidate:
    """
    SQL Candidate with complete metadata.

    Lifecycle:
    1. Generation: sql, raw_response, source, created_iter, created_at
    2. Execution: exec_info, valid, syntax_only_valid
    3. Scoring/Verification: raw_score, confidence, verifier_scores, issues, reasoning, updated_iter
    """
    # =========================================================================
    # Basic Information (set during generation)
    # =========================================================================
    sql: str = ""                           # Extracted SQL text
    raw_response: str = ""                  # Raw LLM response
    source: str = "unknown"                 # Source: 'elicit' or 'mutation'

    # =========================================================================
    # Execution Information (set after SQL execution)
    # =========================================================================
    exec_info: Dict[str, Any] = field(default_factory=dict)
    # exec_info structure:
    # {
    #     'syntax_valid': bool,
    #     'has_result': bool,
    #     'num_rows': int,         # Number of result rows
    #     'result_hash': int,      # Hash of execution result
    #     'error_msg': str,        # Error message if failed
    #     'result': Any,           # Actual result (list of rows)
    # }

    valid: bool = False                     # syntax_valid AND has_result
    syntax_only_valid: bool = False         # Only syntax is valid

    # =========================================================================
    # Scoring & Verification Information (set by critic.py + score.py)
    # =========================================================================
    raw_score: float = 0.0                  # s_raw(c): LLM verifier score (set once by critic.py)
    confidence: float = -1.0                # Eq.6 Conf(c): -1 invalid, 0 empty/TLE, s_raw otherwise
    consistency_bonus: float = 0.0          # Eq.8 Const(c): log(1+count) across pool candidates with same exec result
    score_count: int = 0                    # 0 = unscored, 1 = scored
    reward_score: Optional[float] = None    # Scalar reward-model score for reward reranking
    pairwise_score: Optional[float] = None  # Backward-compatible alias for normalized reward utility
    pairwise_utility: Optional[float] = None  # Reward score min-max normalized over valid candidates

    # Verifier scores (set once by critic.py)
    verifier_scores: Optional[Dict[str, float]] = None
    # Dynamic rubric map from critic output, e.g. {'score': 8.0} for
    # 1-score prompts or four rubric fields for 4-score prompts.

    verifier_raw_response: Optional[str] = None  # Raw verifier response

    # Verifier feedback (co-evolve with LLM critic)
    issues: Optional[str] = None            # Issues identified by verifier
    reasoning: Optional[str] = None         # Reasoning from verifier
    discrepancy_summary: Optional[str] = None  # Main semantic gap summary
    root_causes: List[Dict[str, str]] = field(default_factory=list)  # Clause-level root causes
    requirement_checklist: List[Dict[str, str]] = field(default_factory=list)  # Requirement coverage
    matches_reference_semantics: Optional[bool] = None  # Semantic match judgment
    used_reference_signal: Optional[bool] = None  # Whether hidden teacher reference was used
    next_target: Optional[str] = None       # Next mutation target suggested by verifier
    targets: List[str] = field(default_factory=list)  # All mutation targets across iterations

    # =========================================================================
    # Timestamp & Provenance
    # =========================================================================
    created_iter: int = 0                   # Iteration when first generated (visibility/provenance)
    updated_iter: int = 0                   # Iteration when score was most recently refreshed
    created_at: str = ""                    # ISO timestamp when created
    llm_metadata: Dict[str, Any] = field(default_factory=dict)  # Prompt/response token stats and call metadata

    # =========================================================================
    # Utility-based selection bookkeeping
    # =========================================================================
    selection_count: int = 0                # Incremented each time this candidate is
                                            # sampled as a mutation base.
    utility: float = 0.0                    # u_t(c) from Eq. 7
    ucb_score: float = 0.0                  # Legacy serialized field kept for compatibility

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for serialization."""
        return {
            'sql': self.sql,
            'raw_response': self.raw_response,
            'source': self.source,
            'exec_info': self.exec_info,
            'valid': self.valid,
            'syntax_only_valid': self.syntax_only_valid,
            'raw_score': self.raw_score,
            'confidence': self.confidence,
            'verifier_scores': self.verifier_scores,
            'reward_score': self.reward_score,
            'pairwise_score': self.pairwise_score,
            'pairwise_utility': self.pairwise_utility,
            'verifier_raw_response': self.verifier_raw_response,
            'next_target': self.next_target,
            'targets': self.targets,
            'issues': self.issues,
            'reasoning': self.reasoning,
            'discrepancy_summary': self.discrepancy_summary,
            'root_causes': self.root_causes,
            'requirement_checklist': self.requirement_checklist,
            'matches_reference_semantics': self.matches_reference_semantics,
            'used_reference_signal': self.used_reference_signal,
            'consistency_bonus': self.consistency_bonus,
            'score_count': self.score_count,
            'created_iter': self.created_iter,
            'updated_iter': self.updated_iter,
            'created_at': self.created_at,
            'llm_metadata': self.llm_metadata,
            'selection_count': self.selection_count,
            'utility': self.utility,
            'ucb_score': self.ucb_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Candidate':
        """Create from dict (for deserialization)."""
        return cls(
            sql=data.get('sql', ''),
            raw_response=data.get('raw_response', ''),
            source=data.get('source', 'unknown'),
            exec_info=data.get('exec_info', {}),
            valid=data.get('valid', False),
            syntax_only_valid=data.get('syntax_only_valid', False),
            raw_score=data.get('raw_score', 0.0),
            confidence=data.get('confidence', -1.0),
            verifier_scores=data.get('verifier_scores'),
            reward_score=data.get('reward_score'),
            pairwise_score=data.get('pairwise_score'),
            pairwise_utility=data.get('pairwise_utility'),
            verifier_raw_response=data.get('verifier_raw_response'),
            next_target=data.get('next_target'),
            targets=data.get('targets', []),
            issues=data.get('issues'),
            reasoning=data.get('reasoning'),
            discrepancy_summary=data.get('discrepancy_summary'),
            root_causes=data.get('root_causes', []),
            requirement_checklist=data.get('requirement_checklist', []),
            matches_reference_semantics=data.get('matches_reference_semantics'),
            used_reference_signal=data.get('used_reference_signal'),
            consistency_bonus=data.get('consistency_bonus', 0.0),
            score_count=data.get('score_count', 0),
            created_iter=data.get('created_iter', 0),
            updated_iter=data.get('updated_iter', data.get('created_iter', 0)),
            created_at=data.get('created_at', ''),
            llm_metadata=data.get('llm_metadata', {}),
            selection_count=data.get('selection_count', 0),
            utility=data.get('utility', 0.0),
            ucb_score=data.get('ucb_score', 0.0),
        )


@dataclass
class Problem:
    """
    Problem Instance with complete metadata and state.

    Lifecycle:
    1. Initialization: Static data from dataloader
    2. Evolution: pool, selected_candidates (reset per M run)
    3. Export: final candidates for output
    """
    # =========================================================================
    # Static Data (from dataloader, immutable across M runs)
    # =========================================================================
    prompt: str = ""                        # Assembled schema + question (input_seq)
    schema: str = ""                        # Database schema
    question: str = ""                      # Natural language question
    hint: str = ""                          # Per-example hint/evidence
    db_id: str = ""                         # Database identifier
    db_path: str = ""                       # Path to database file
    gold_sql: str = ""                      # Ground truth SQL
    ground_truth: Any = None                # Ground truth result (for evaluation)
    instruction: str = ""                   # Full instruction text

    # =========================================================================
    # Evolution State (reset per M run via initialize_problems)
    # =========================================================================
    pool: Optional[Any] = None              # Pool instance (candidate pool)
    early_stop: bool = False                # Whether early stopped
    early_stop_reason: Optional[str] = None # Reason for early stop
    selected_candidates: List[Any] = field(default_factory=list)
    top_k_candidates: List[Any] = field(default_factory=list)
    n_valid: int = 0                        # Number of valid candidates in pool
    _next_round_strategy: Optional[Any] = None  # Experience mode: next round strategy
    _evolve_terminated: bool = False        # Global early termination flag
    round_summary: str = ""                 # Group critic summary for current round
    cumulative_summary: str = ""            # Group critic cumulative cross-round summary

    # =========================================================================
    # Iteration Method State
    # =========================================================================
    candidates: List[Any] = field(default_factory=list)
    candidate_history: List[List[Any]] = field(default_factory=list)
