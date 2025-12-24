"""
Debug utilities for SQL Self-Evolve.

Components:
1. analysis: Cross-model comparison and SQL complexity analysis

Note:
- Clause-level error detection moved to sql_repair/detector/
- Checkpoint extraction in utils/parser/
  - for_eval.py: Single-shard extraction for pass@K evaluation
  - for_critic.py: Multi-shard extraction for critic training data
"""

from .analysis import CrossCompareAnalyzer, analyze_sql_complexity

__all__ = ['CrossCompareAnalyzer', 'analyze_sql_complexity']
