"""
Preprocessing utilities for SQL data.

- input_seq: Prepare input sequences for models
- dataloader: Dataset loaders for Spider, BIRD, SynSQL

Note: SQL execution moved to utils.eval.sql_execution
"""

# Dataset loaders (lazy import to avoid circular deps)
from .dataloader import (
    load_spider,
    load_bird,
    load_synsql,
)

__all__ = [
    'load_spider',
    'load_bird',
    'load_synsql',
]
