"""
Self-Evolve Variants.

Three main approaches:

1. IterationEvolve:
   - Markovian per-round aggregation
   - Selection based on execution results (random or exec-first)
   - No LLM-based scoring

2. LineageEvolve:
   - LLM critic for confidence scoring (0-10 scale)
   - Target-directed mutation (SELECT, WHERE, JOIN, etc.)
   - Full candidate lineage tracking with scores
   - Early stopping for high-confidence consistent results

3. LineageEvolveAdaptive:
   - Critic-guided adaptive generation (auxiliary vs solution per group)
   - Experience accumulation across rounds
   - Experience and candidates both deduplicated and scored
   - Group-level strategy: each group generates one type only

ProblemState Integration:
- All candidates tracked with created_iter (earliest timestamp)
- Deduplication preserves earliest timestamp
- Evaluation at time t only sees candidates with created_iter <= t
"""

from .iteration_evolve import IterationEvolve
from .lineage_evolve import LineageEvolve
from .lineage_evolve_adaptive import LineageEvolveAdaptive

__all__ = [
    'IterationEvolve',
    'LineageEvolve',
    'LineageEvolveAdaptive',
]
