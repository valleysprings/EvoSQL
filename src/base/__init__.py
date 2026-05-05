"""
Base utilities for Self-Evolve.

Data Structures:
- Candidate: SQL candidate with complete metadata
- Problem: Problem instance with state management

Policies:
- EarlyStopPolicy: Three-level early stop policy

Operators (import directly from base.critic / base.generator):
- critic: LLM-based scoring
- generator: SQL generation (candidates)

Memory (import from memory module):
- Pool: Unified per-problem state with candidate pool
- Router: disabled with the experience/auxiliary-SQL branch

Variant Architecture:
- SelfEvolve: Markovian aggregation, no LLM scoring
- CoEvolve: Critic-based scoring, target-directed mutation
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
