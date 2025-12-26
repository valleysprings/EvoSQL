"""
Self-Evolve with Self-Aggregation for SQL Generation

Two main approaches:

1. IterationEvolve:
   - Markovian per-round aggregation
   - Selection based on execution results (random or exec-first)
   - No LLM-based scoring

2. LineageEvolve:
   - LLM critic for confidence scoring (0-10 scale)
   - Target-directed mutation (SELECT, WHERE, JOIN, etc.)
   - Full candidate lineage tracking with scores
   - Early stopping for high-confidence consistent results

ProblemState:
- Unified per-problem state with candidate pool
- All candidates tracked with created_iter (earliest timestamp)
- Deduplication preserves earliest timestamp
- Evaluation at time t only sees candidates with created_iter <= t
- Built-in checkpoint/resume support

Usage:
    python src/run.py --method iteration --model MODEL --dataset spider --output DIR
    python src/run.py --method lineage --model MODEL --dataset spider --output DIR

Structure:
    base/           - BaseSelfEvolve + ProblemState
    variants/       - IterationEvolve, LineageEvolve
    debug/          - Debug utilities
"""

from .base import BaseSelfEvolve, ProblemState
from .variants import (
    IterationEvolve,
    LineageEvolve,
)

__all__ = [
    'BaseSelfEvolve',
    'ProblemState',
    'IterationEvolve',
    'LineageEvolve',
]
