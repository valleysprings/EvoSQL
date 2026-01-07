# Prompt templates for SQL generation
#
# Structure:
# - system_prompts.py      : System prompts (ELICIT, AGGREGATE, CRITIC)
# - inference.py           : build_elicit_prompt (used by all variants)
# - iteration_prompts.py   : Iteration-evolve prompts (exec_aggregate, none_exec_aggregate)
# - lineage_prompts.py     : Lineage-evolve prompts (score_and_target, aggregated_mutation)

# ==============================================================================
# System Prompts
# ==============================================================================
from .system_prompts import (
    SQL_EXPERT_SYSTEM_ELICIT,
    SQL_EXPERT_SYSTEM_AGGREGATE,
    SQL_EXPERT_SYSTEM_CRITIC,
)

# ==============================================================================
# Elicit Prompt (used by all variants for round 0)
# ==============================================================================
from .inference import (
    INPUT_PROMPT_TEMPLATE,
    GENERATION_INSTRUCTIONS,
    build_elicit_prompt,
)

# ==============================================================================
# Iteration-Evolve Prompts
# ==============================================================================
from .iteration_prompts import (
    exec_aggregate,
    none_exec_aggregate,
)

# ==============================================================================
# Lineage-Evolve Prompts
# ==============================================================================
from .lineage_prompts import (
    aggregated_mutation,
    score_and_target,
    format_exec_status,
    MUTATION_INSTRUCTIONS,
)

# Re-export parse_score_and_target from utils.parser.llm
from utils.parser.llm import parse_score_and_target, MUTATION_TARGETS


__all__ = [
    # System Prompts
    'SQL_EXPERT_SYSTEM_ELICIT',
    'SQL_EXPERT_SYSTEM_AGGREGATE',
    'SQL_EXPERT_SYSTEM_CRITIC',
    # Elicit (all variants)
    'INPUT_PROMPT_TEMPLATE',
    'GENERATION_INSTRUCTIONS',
    'build_elicit_prompt',
    # Iteration-Evolve
    'exec_aggregate',
    'none_exec_aggregate',
    # Lineage-Evolve
    'aggregated_mutation',
    'score_and_target',
    'format_exec_status',
    'parse_score_and_target',
    'MUTATION_TARGETS',
    'MUTATION_INSTRUCTIONS',
]
