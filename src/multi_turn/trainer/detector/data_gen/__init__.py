"""
Data Generation for SQL Critic Training.

Corresponds to: sh/multi_turn/critic-data/

Components:
- error_types: Error type definitions (ClauseType, ErrorType, etc.)
- clause_detector: Rule-based clause-level error detection
- filter_critic_data: Filter and prepare critic training data
"""

from .error_types import ClauseType, ErrorType, ClauseError, DetectionResult
from .clause_detector import ClauseErrorDetector

__all__ = [
    'ClauseType',
    'ErrorType',
    'ClauseError',
    'DetectionResult',
    'ClauseErrorDetector',
]
