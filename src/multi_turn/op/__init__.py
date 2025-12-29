"""
Operators for lineage-based self-evolve.

Two main operators:
- critic: LLM-based scoring and target selection
- generator: Prompt generation (elicit + aggregation + overgen)

Note: execute_to_pool is in base/candidate_executor.py
"""

from multi_turn.op.critic_operator import critic
from multi_turn.op.generator_operator import (
    build_elicit_prompt,
    build_aggregated_prompt,
    run_overgen,
)

__all__ = [
    'critic',
    'build_elicit_prompt',
    'build_aggregated_prompt',
    'run_overgen',
]
