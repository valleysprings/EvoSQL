"""
Self-Evolve with Self-Aggregation for SQL Generation

Supports multiple evolution methods:
1. RSA (Random Sample Aggregation) - Original method, baseline
2. V2 (Execution-based Selection) - Uses SQL execution for selection
3. Skeleton (Skeleton-based Mutation) - Extracts skeleton, targeted mutations
4. V3 (Skeleton-Constrained with Verifier) - RECOMMENDED for production

Version Selector:
    --method rsa       Fast, simple, baseline
    --method v2        Exec-based selection
    --method skeleton  Skeleton + random mutation
    --method v3        RECOMMENDED: Skeleton + controlled mutation + verifier + router

Usage:
    python run_sql_self_evolve.py --method v3 --model MODEL --dataset spider --output DIR

Refactored Structure:
    base/           - Common utilities (SQL, prompts, checkpoints, etc.)
    core/           - Abstract base class
    variants/       - Concrete implementations (RSA, V2, Skeleton, V3)
"""

# Base utilities
from .base import (
    # SQL utilities
    extract_sql_from_response,
    execute_sql_check,
    execute_candidates_parallel,
    get_exec_status_string,
    # Skeleton utilities
    extract_skeleton,
    check_consistency,
    run_verifier_batch,
    # Checkpoint utilities
    load_latest_checkpoint,
    save_checkpoint,
    # Evaluation utilities
    evaluate_candidates,
    evaluate_iteration,
    # Context utilities
    manage_context_window,
    flatten_candidates,
    uniform_sample,
    # Data structures
    CandidatePool,
)

# Core base class
from .core import BaseSelfEvolve

# Variant implementations
from .variants import (
    RSASelfEvolve,
    ExecutionBasedSelfEvolve,
    SkeletonSelfEvolve,
    ConstrainedSelfEvolve,
)

# Convenience function imports
from .variants.rsa import self_evolve_loop as rsa_evolve_loop
from .variants.execution_based import (
    self_evolve_loop_v2,
    self_evolve_loop as execution_evolve_loop,
)
from .variants.skeleton import skeleton_evolve_loop
from .variants.constrained import (
    skeleton_constrained_evolve_loop as v3_evolve_loop,
    check_consistency,
)

__all__ = [
    # Base utilities
    'extract_sql_from_response',
    'execute_sql_check',
    'execute_candidates_parallel',
    'get_exec_status_string',
    'extract_skeleton',
    'check_consistency',
    'run_verifier_batch',
    'load_latest_checkpoint',
    'save_checkpoint',
    'evaluate_candidates',
    'evaluate_iteration',
    'manage_context_window',
    'flatten_candidates',
    'uniform_sample',
    'CandidatePool',
    # Core
    'BaseSelfEvolve',
    # Variants
    'RSASelfEvolve',
    'ExecutionBasedSelfEvolve',
    'SkeletonSelfEvolve',
    'ConstrainedSelfEvolve',
    # Convenience functions
    'rsa_evolve_loop',
    'self_evolve_loop_v2',
    'execution_evolve_loop',
    'skeleton_evolve_loop',
    'v3_evolve_loop',
]

# Legacy aliases for backward compatibility
self_evolve_loop = rsa_evolve_loop
self_evolve_iteration = None  # Removed - use class method instead
select_top_candidates = None  # Removed - use ExecutionBasedSelfEvolve.select_candidates
