"""
Self-Evolve with Self-Aggregation for SQL Generation

Supports multiple evolution methods:
1. V1 (RSA - Random Sample Aggregation) - Baseline
2. V2 (Execution-based Selection) - Uses SQL execution for selection
3. V3 (Hybrid with LLM Verifier) - RECOMMENDED for production

Usage:
    python run_sql_self_evolve.py --method v3 --model MODEL --dataset spider --output DIR

Structure:
    base/           - Abstract base class + common utilities
    variants/       - Concrete implementations (V1, V2, V3)
    debug/          - Debug utilities (analysis, on-the-fly detection)
"""

# Base utilities and core class
from .base import (
    # Core base class
    BaseSelfEvolve,
    # SQL utilities
    extract_sql_from_response,
    execute_sql_check,
    execute_candidates_parallel,
    get_exec_status_string,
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

# Variant implementations
from .variants import (
    RSASelfEvolve,
    ExecutionBasedSelfEvolve,
    HybridSelfEvolve,
    SkeletonSelfEvolve,  # Alias for backward compatibility
)

__all__ = [
    # Core
    'BaseSelfEvolve',
    # Variants
    'RSASelfEvolve',
    'ExecutionBasedSelfEvolve',
    'HybridSelfEvolve',
    'SkeletonSelfEvolve',
    # Base utilities
    'extract_sql_from_response',
    'execute_sql_check',
    'execute_candidates_parallel',
    'get_exec_status_string',
    'load_latest_checkpoint',
    'save_checkpoint',
    'evaluate_candidates',
    'evaluate_iteration',
    'manage_context_window',
    'flatten_candidates',
    'uniform_sample',
    'CandidatePool',
]
