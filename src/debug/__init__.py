"""
Debug utilities for SQL Self-Evolve.

Components:
1. OnTheFlyDebugger: Real-time detection of high-confidence wrong predictions
2. CheckpointAnalyzer: Single checkpoint analysis
3. CrossCompareAnalyzer: Cross-model/method comparison of false positives
"""

from .on_the_fly import OnTheFlyDebugger
from .checkpoint_analyzer import CheckpointAnalyzer
from .cross_compare import CrossCompareAnalyzer

__all__ = ['OnTheFlyDebugger', 'CheckpointAnalyzer', 'CrossCompareAnalyzer']
