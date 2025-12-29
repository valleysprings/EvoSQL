"""
Base utilities and abstract base class for Self-Evolve.

Core:
- BaseSelfEvolve: Abstract base class for all self-evolve variants
- ProblemState: Unified per-problem state with candidate pool
- EarlyStopPolicy: Three-level early stop policy
- PipelineMixin: Mini-batch pipeline for CPU-GPU overlap

Key Design Principles:
1. EARLIEST TIMESTAMP: When duplicate SQL is found, keep the earliest created_iter
2. DEDUPLICATION: By normalized SQL text AND equivalent execution results
3. COUNT TRACKING: Duplicate SQLs increment count for consistency analysis
4. CHECKPOINT/RESUME: Built into ProblemState (to_dict/from_dict, save/load_checkpoint)
5. CONSISTENCY BONUS: Reward candidates whose results agree with others

Variant Architecture:
- IterationEvolve: Markovian aggregation, no LLM scoring
- LineageEvolve: Critic-based scoring, target-directed mutation
"""

from .candidate_pool import ProblemState
from .base_evolve import BaseSelfEvolve
from .early_stop import EarlyStopPolicy, compute_consistency_score, compute_all_consistency_scores
from .batched_evolve_pipeline import PipelineMixin

__all__ = [
    'BaseSelfEvolve',
    'ProblemState',
    'EarlyStopPolicy',
    'PipelineMixin',
    'compute_consistency_score',
    'compute_all_consistency_scores',
]
