"""
Self-Evolve with Self-Aggregation for SQL Generation

Supports multiple evolution methods:
1. V1 (RSA - Random Sample Aggregation) - Baseline
2. V2 (Execution-based Selection) - Uses SQL execution for selection
3. V3 (Skeleton-based with Verifier) - RECOMMENDED for production

Usage:
    python run_sql_self_evolve.py --method v3 --model MODEL --dataset spider --output DIR

Structure:
    base/           - Common utilities (SQL, prompts, checkpoints, etc.)
    core/           - Abstract base class
    variants/       - Concrete implementations (V1, V2, V3)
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
]
