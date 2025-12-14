"""
Clause-level Error Detector

Detects errors at the clause level:
- SELECT: wrong columns, missing columns, wrong aggregation
- FROM: wrong table, missing table
- WHERE: wrong operator, wrong value, wrong logic
- JOIN: wrong join type, wrong join condition
- GROUP BY: wrong grouping
- ORDER BY: wrong order
"""

from .error_types import ErrorType, ClauseError, DetectionResult
from utils.sql_parser import SQLParser
from .clause_detector import ClauseErrorDetector

__all__ = ['ErrorType', 'ClauseError', 'DetectionResult', 'SQLParser', 'ClauseErrorDetector']
