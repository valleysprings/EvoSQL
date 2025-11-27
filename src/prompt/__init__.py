# Prompt templates for SQL generation

from .evolve import (
    build_elicit_prompt,
    build_aggregation_prompt,
    build_sql_evolve_prompt,  # Legacy
    SQL_ELICIT_SYSTEM,
    SQL_ELICIT_INSTRUCTIONS,
    SQL_AGGREGATION_SYSTEM,
    SQL_AGGREGATION_INSTRUCTIONS,
)

from .skeleton_mutation import (
    build_skeleton_extract_prompt,
    build_mutation_prompt,
    build_confidence_prompt,
    build_aggregate_with_confidence_prompt,
    get_mutation_targets_for_iteration,
    parse_confidence_score,
    MUTATION_TARGETS,
)

__all__ = [
    # Elicit/Aggregation prompts
    'build_elicit_prompt',
    'build_aggregation_prompt',
    'build_sql_evolve_prompt',
    'SQL_ELICIT_SYSTEM',
    'SQL_ELICIT_INSTRUCTIONS',
    'SQL_AGGREGATION_SYSTEM',
    'SQL_AGGREGATION_INSTRUCTIONS',
    # Skeleton mutation prompts
    'build_skeleton_extract_prompt',
    'build_mutation_prompt',
    'build_confidence_prompt',
    'build_aggregate_with_confidence_prompt',
    'get_mutation_targets_for_iteration',
    'parse_confidence_score',
    'MUTATION_TARGETS',
]
