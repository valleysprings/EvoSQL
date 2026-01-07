"""
Operators for lineage-based self-evolve.

Operators:
- critic: LLM-based scoring and target selection
- critic_adaptive: Pre-evaluation and scoring for adaptive evolution
- generator: Prompt generation (elicit + aggregation + overgen)

Note: execute_to_pool is in memory/executor.py
"""

from op.critic_operator import critic
from op.critic_adaptive_operator import (
    pre_evaluate_groups,
    generate_and_execute_auxiliary,
    score_candidates_and_experience,
    decide_next_round_strategy,
    score_and_decide_parallel,
)
from op.generator_operator import (
    build_elicit_prompt,
    build_aggregated_prompt,
    run_overgen,
)

__all__ = [
    # Original critic
    'critic',
    # Adaptive critic
    'pre_evaluate_groups',
    'generate_and_execute_auxiliary',
    'score_candidates_and_experience',
    'decide_next_round_strategy',
    'score_and_decide_parallel',
    # Generator
    'build_elicit_prompt',
    'build_aggregated_prompt',
    'run_overgen',
]
