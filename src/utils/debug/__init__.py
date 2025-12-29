"""
Debug analysis tools for TTS² Self-Evolve.

Modules:
- early_stop_analysis: Analyze early stop and critic accuracy
- method_comparison: Compare lineage vs iteration methods
"""

from .early_stop_analysis import (
    analyze_checkpoint,
    analyze_critic_accuracy,
    analyze_early_stop,
    analyze_consistency_bonus,
)
