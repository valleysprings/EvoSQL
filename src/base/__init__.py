"""
Base utilities for Self-Evolve.

Data Structures:
- Candidate: SQL candidate with complete metadata
- Problem: Problem instance with state management

Policies:
- EarlyStopPolicy: Three-level early stop policy

Operators (import directly from base.critic / base.generator):
- critic: LLM-based scoring
- generator: SQL generation (candidates + experience)

Memory (import from memory module):
- Pool: Unified per-problem state with candidate pool
- Router: Difficulty assessment and strategy routing (experience mode)

Variant Architecture:
- IterationEvolve: Markovian aggregation, no LLM scoring
- LineageEvolve: Critic-based scoring, target-directed mutation (with optional experience mode)
"""

from .early_stop import EarlyStopPolicy
from .structures import (
    Candidate,
    Problem,
)

__all__ = [
    'EarlyStopPolicy',
    # Data structures
    'Candidate',
    'Problem',
]
