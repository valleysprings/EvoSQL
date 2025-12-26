"""
Evaluation utilities for SQL execution and result comparison.

This module provides unified SQL execution and evaluation:
- execute_sql: Execute single SQL query
- execute_sqls_parallel: Batch parallel execution
- execute_sql_check: Execute SQL and return detailed result dict (for self-evolve)
- execute_candidates_parallel: Batch execution for candidates (for self-evolve)
- compare_results: Compare execution results (unified interface)
- eval_exec_match: Evaluate if pred SQL matches gold SQL (for reward)
- major_voting: Multi-candidate voting
- pass_at_k_evaluation: Pass@K metric computation

Analysis tools:
- CrossCompareAnalyzer: Cross-model comparison for false positives
- analyze_sql_complexity: SQL complexity analysis using sqlglot

Design principle:
- Eval and Reward use the SAME comparison logic (consistency)
- Default: fast comparison (frozenset equality)
- Optional: precise comparison (column permutation) via permute_columns=True
"""

from .sql_execution import (
    # Core execution
    execute_sql,
    execute_sql_wrapper,
    execute_sql_simple,
    execute_sqls_parallel,
    # Self-evolve execution (intermediate iterations)
    execute_sql_check,
    execute_candidates_parallel,
    execute_candidates_batch,
    # Comparison (unified interface)
    compare_results,
    eval_exec_match,
    # Aggregation methods
    major_voting,
    pass_at_k_evaluation,
)

from .analysis import (
    # Checkpoint analysis
    CrossCompareAnalyzer,
    analyze_sql_complexity,
    compare_complexity,
)
