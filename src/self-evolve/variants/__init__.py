"""
Self-Evolve Variants.

Provides different implementations of the self-evolve algorithm:
- V1 (RSA): Random Sample Aggregation (baseline)
- V2 (Execution): Selection based on SQL execution results
- V3 (Skeleton): Skeleton-based mutation with LLM verifier (recommended)
"""

from .v1_rsa import RSASelfEvolve
from .v2_execution import ExecutionBasedSelfEvolve
from .v3_skeleton import SkeletonSelfEvolve

__all__ = [
    'RSASelfEvolve',
    'ExecutionBasedSelfEvolve',
    'SkeletonSelfEvolve',
]
