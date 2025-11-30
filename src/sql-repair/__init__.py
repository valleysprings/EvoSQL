"""
SQL Repair Module

This module provides:
1. Clause-level error detection for SQL queries
2. Targeted repair based on detected errors
3. Evolution-based training for detector and repairer
"""

from .detector import ClauseErrorDetector
from .repairer import TargetedRepairer

__all__ = ['ClauseErrorDetector', 'TargetedRepairer']
