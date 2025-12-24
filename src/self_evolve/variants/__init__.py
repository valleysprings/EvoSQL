"""
Self-Evolve Variants.

Provides different implementations of the self-evolve algorithm:
- V1 (RSA): Random Sample Aggregation (baseline)
- V2 (Exec): Selection based on SQL execution results
- V3 (Hybrid): Mutation with LLM verifier (recommended)
"""

from .v1_rsa import RSASelfEvolve
from .v2_exec import ExecutionBasedSelfEvolve
from .v3_hybrid import HybridSelfEvolve

# Backward compatibility alias
SkeletonSelfEvolve = HybridSelfEvolve

__all__ = [
    'RSASelfEvolve',
    'ExecutionBasedSelfEvolve',
    'HybridSelfEvolve',
    'SkeletonSelfEvolve',  # Alias for backward compatibility
]
