"""
Multi-turn Evolve Variants.

Two main approaches:

1. SelfEvolve:
   - Markovian per-round aggregation
   - Selection based on execution results (random or exec-first)
   - No LLM-based scoring

2. CoEvolve:
   - LLM critic for confidence scoring (0-10 scale)
   - Target-directed mutation (SELECT, WHERE, JOIN, etc.)
   - Full candidate history tracking with scores
   - Early stopping for high-confidence consistent results
   - Optional experience mode (use_experience=True):
     * Critic-guided adaptive generation (auxiliary vs solution per group)
     * Experience accumulation across rounds
     * Router-based difficulty assessment and strategy routing

Pool Integration:
- All candidates tracked with created_iter (earliest timestamp)
- Deduplication preserves earliest timestamp
- Evaluation at time t only sees candidates with created_iter <= t
"""

from .self_evolve import SelfEvolve
from .co_evolve import CoEvolve

__all__ = [
    'SelfEvolve',
    'CoEvolve',
]
