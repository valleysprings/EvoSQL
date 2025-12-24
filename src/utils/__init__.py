"""
Utils module for SQL-R2.

Structure:
- parser/: Parse SQL and LLM outputs
  - llm: Parse LLM responses to extract SQL
  - sql: SQL string parsing
  - for_eval: Single-shard extraction for pass@K evaluation
  - for_critic: Multi-shard extraction for critic training
- preprocess/: Data preprocessing
  - input_seq: Prepare input sequences
  - sql_exec: SQL execution and validation
"""

# Re-export commonly used functions for backward compatibility
from .parser import (
    extract_sql_from_response,
    get_exec_status_string,
)

from .preprocess import (
    execute_sql_check,
    execute_candidates_parallel,
)

__all__ = [
    'extract_sql_from_response',
    'get_exec_status_string',
    'execute_sql_check',
    'execute_candidates_parallel',
]
