"""
Debug utilities for SQL Self-Evolve.

Components:
1. analysis: Cross-model comparison and SQL complexity analysis
2. clause_detector: Clause-level error detection

Note: Checkpoint extraction moved to utils/extraction/
  - for_eval.py: Single-shard extraction for pass@K evaluation
  - for_critic.py: Multi-shard extraction for critic training data
"""

from .analysis import CrossCompareAnalyzer, analyze_sql_complexity

__all__ = ['CrossCompareAnalyzer', 'analyze_sql_complexity']
