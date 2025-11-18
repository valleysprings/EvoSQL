"""
Self-Evolve with Self-Aggregation

Improved self-evolution strategy for code generation.
"""

from .self_aggregation import (
    self_evolve_loop,
    self_evolve_iteration,
    aggregate_prompt,
    build_prompt,
    uniform_sample,
    manage_context_window,
    evaluate_candidates,
    evaluate_iteration,
)

__all__ = [
    'self_evolve_loop',
    'self_evolve_iteration',
    'aggregate_prompt',
    'build_prompt',
    'uniform_sample',
    'manage_context_window',
    'evaluate_candidates',
    'evaluate_iteration',
]
