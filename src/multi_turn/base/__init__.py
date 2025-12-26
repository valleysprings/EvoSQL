"""
Base utilities and abstract base class for Self-Evolve.

Core:
- BaseSelfEvolve: Abstract base class for all self-evolve variants
- ProblemState: Unified per-problem state with candidate pool

Key Design Principles:
1. EARLIEST TIMESTAMP: When duplicate SQL is found, keep the earliest created_iter
2. DEDUPLICATION: By normalized SQL text AND equivalent execution results
3. COUNT TRACKING: Duplicate SQLs increment count for consistency analysis
4. CHECKPOINT/RESUME: Built into ProblemState (to_dict/from_dict, save/load_checkpoint)

Variant Architecture:
- IterationEvolve: Markovian aggregation, no LLM scoring
- LineageEvolve: Critic-based scoring, target-directed mutation
"""

from .candidate_pool import ProblemState
from .base_evolve import BaseSelfEvolve

__all__ = [
    'BaseSelfEvolve',
    'ProblemState',
]
