# Prompt templates for SQL generation
#
# Structure:
# - system_prompts.py : System prompts (ELICIT, AGGREGATE, CRITIC)
# - inference.py      : build_elicit_prompt (used by all variants)
# - v1_rsa.py         : V1 aggregation prompt
# - v2_exec.py        : V2 aggregation prompt (with exec info)
# - v3_hybrid.py      : V3 scoring + mutation prompts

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
    build_elicit_prompt,
)

# ==============================================================================
# V1 RSA - Aggregation prompt
# ==============================================================================
from .v1_rsa import (
    build_rsa_aggregate_prompt,
    aggregate_prompt,  # Legacy alias
)

# ==============================================================================
# V2 Exec - Aggregation prompt with execution info
# ==============================================================================
from .v2_exec import (
    build_aggregation_prompt,
)

# ==============================================================================
# V3 Hybrid - Scoring + Mutation prompts
# ==============================================================================
from .v3_hybrid import (
    build_aggregated_mutation_prompt,
    build_score_and_target_prompt,
    format_exec_status,
    MUTATION_TARGETS,
    MUTATION_INSTRUCTIONS,
)

# Re-export parse_score_and_target from utils.parser.llm
from utils.parser.llm import parse_score_and_target


__all__ = [
    # System Prompts
    'SQL_EXPERT_SYSTEM_ELICIT',
    'SQL_EXPERT_SYSTEM_AGGREGATE',
    'SQL_EXPERT_SYSTEM_CRITIC',
    # Elicit (all variants)
    'INPUT_PROMPT_TEMPLATE',
    'build_elicit_prompt',
    # V1 RSA
    'build_rsa_aggregate_prompt',
    'aggregate_prompt',
    # V2 Exec
    'build_aggregation_prompt',
    # V3 Hybrid
    'build_aggregated_mutation_prompt',
    'build_score_and_target_prompt',
    'format_exec_status',
    'parse_score_and_target',
    'MUTATION_TARGETS',
    'MUTATION_INSTRUCTIONS',
]
