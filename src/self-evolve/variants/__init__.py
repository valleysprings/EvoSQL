"""
Self-Evolve Variants.

Provides different implementations of the self-evolve algorithm:
- RSA: Random Sample Aggregation (baseline)
- ExecutionBased: Selection based on SQL execution results (V2)
- Skeleton: Skeleton-based mutation with LLM confidence
- Constrained: Skeleton-constrained with verifier (V3)
"""

from .rsa import RSASelfEvolve
from .execution_based import ExecutionBasedSelfEvolve
from .skeleton import SkeletonSelfEvolve
from .constrained import ConstrainedSelfEvolve

__all__ = [
    'RSASelfEvolve',
    'ExecutionBasedSelfEvolve',
    'SkeletonSelfEvolve',
    'ConstrainedSelfEvolve',
]
