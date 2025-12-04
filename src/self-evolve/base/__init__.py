"""
Base utilities for Self-Evolve.

This module provides shared functionality:
- sql_utils: SQL extraction and execution (in utils/)
- skeleton_utils: Skeleton extraction, verifier, consistency (in utils/)
- checkpoint: Checkpoint save/load
- evaluation: Candidate evaluation
- candidate_pool: Candidate pool data structure
- context: Context window management
"""

import os
import sys
# Add src directory to path for utils imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

# Re-export from utils module
from utils.sql_utils import (
    extract_sql_from_response,
    execute_sql_check,
    execute_candidates_parallel,
    get_exec_status_string,
)

from utils.skeleton_utils import (
    extract_skeleton,
    extract_skeleton_simple,
    check_consistency,
    run_verifier_batch,
    load_llm_config,
    DEFAULT_SKELETON_TEMPERATURE,
    DEFAULT_SKELETON_MAX_TOKENS,
    DEFAULT_VERIFIER_TEMPERATURE,
    DEFAULT_VERIFIER_MAX_TOKENS,
    DEFAULT_EXEC_TIMEOUT,
    DEFAULT_VALID_RATIO_THRESHOLD,
    DEFAULT_CONSISTENCY_THRESHOLD,
)

from .checkpoint import (
    load_latest_checkpoint,
    save_checkpoint,
)

from .evaluation import (
    evaluate_candidates,
    evaluate_iteration,
)

from .context import (
    manage_context_window,
    flatten_candidates,
    uniform_sample,
)

from .candidate_pool import CandidatePool

__all__ = [
    # SQL utils
    'extract_sql_from_response',
    'execute_sql_check',
    'execute_candidates_parallel',
    'get_exec_status_string',
    # Skeleton utils
    'extract_skeleton',
    'extract_skeleton_simple',
    'check_consistency',
    'run_verifier_batch',
    'load_llm_config',
    'DEFAULT_SKELETON_TEMPERATURE',
    'DEFAULT_SKELETON_MAX_TOKENS',
    'DEFAULT_VERIFIER_TEMPERATURE',
    'DEFAULT_VERIFIER_MAX_TOKENS',
    'DEFAULT_EXEC_TIMEOUT',
    'DEFAULT_VALID_RATIO_THRESHOLD',
    'DEFAULT_CONSISTENCY_THRESHOLD',
    # Checkpoint
    'load_latest_checkpoint',
    'save_checkpoint',
    # Evaluation
    'evaluate_candidates',
    'evaluate_iteration',
    # Context
    'manage_context_window',
    'flatten_candidates',
    'uniform_sample',
    # Candidate pool
    'CandidatePool',
]
