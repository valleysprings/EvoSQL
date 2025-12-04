"""
Utils module for SQL-R2.

Contains:
- prepare_input_seq: Input sequence preparation
- sql_utils: SQL extraction and execution
- skeleton_utils: Skeleton extraction, verifier, consistency check
"""

from .sql_utils import (
    extract_sql_from_response,
    execute_sql_check,
    execute_candidates_parallel,
    get_exec_status_string,
)

from .skeleton_utils import (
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
]
