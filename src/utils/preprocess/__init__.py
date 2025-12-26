"""
Preprocessing utilities for SQL data.

- input_seq: Prepare input sequences for models
- dataloader: Dataset loaders for Spider, BIRD, SynSQL
- sql_exec: SQL execution and validation (now in utils.eval.sql_execution)
"""

# Re-export from unified location for backward compatibility
from utils.eval.sql_execution import (
    execute_sql_check,
    execute_candidates_parallel,
)

# Dataset loaders
from utils.preprocess.dataloader import (
    load_spider,
    load_bird,
    load_synsql,
)

__all__ = [
    'execute_sql_check',
    'execute_candidates_parallel',
    'load_spider',
    'load_bird',
    'load_synsql',
]
