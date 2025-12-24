"""
Preprocessing utilities for SQL data.

- input_seq: Prepare input sequences for models
- sql_exec: SQL execution and validation (now in utils.eval.sql_execution)
"""

# Re-export from unified location for backward compatibility
from utils.eval.sql_execution import (
    execute_sql_check,
    execute_candidates_parallel,
)

__all__ = [
    'execute_sql_check',
    'execute_candidates_parallel',
]
