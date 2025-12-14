"""
Utils module for SQL-R2.

Structure:
- extraction/: Extract candidates from checkpoints
  - for_eval: Single-shard extraction for pass@K evaluation
  - for_critic: Multi-shard extraction for critic training
- parser/: Parse SQL and LLM outputs
  - llm: Parse LLM responses to extract SQL
  - sql: SQL string parsing
  - skeleton: SQL skeleton extraction and verification
- preprocess/: Data preprocessing
  - input_seq: Prepare input sequences
  - sql_exec: SQL execution and validation
"""

# Re-export commonly used functions for backward compatibility
from .parser import (
    extract_sql_from_response,
    get_exec_status_string,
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

from .preprocess import (
    execute_sql_check,
    execute_candidates_parallel,
)

__all__ = [
    # Parser - LLM
    'extract_sql_from_response',
    'get_exec_status_string',
    # Parser - Skeleton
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
    # Preprocess - SQL execution
    'execute_sql_check',
    'execute_candidates_parallel',
]
