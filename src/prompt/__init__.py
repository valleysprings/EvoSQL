# Prompt templates for SQL generation
#
# File naming convention: v{version}_{variant}.py
# - v1_rsa.py         : V1 RSA (Random Sample Aggregation) - baseline
# - v2_execution.py   : V2 Execution-Based (Elicit + Aggregation with exec info)
# - v3_skeleton.py    : V3 Skeleton (skeleton extraction + mutation + verifier)
# - inference.py      : Inference/Evaluation prompts (all variants)

# ==============================================================================
# V1 RSA prompts (baseline variant)
# ==============================================================================
from .v1_rsa import (
    build_rsa_aggregate_prompt,
    aggregate_prompt,  # Legacy alias
    RSA_SQL_SYSTEM,
    RSA_SQL_INSTRUCTIONS,
)

# ==============================================================================
# V2 Execution-Based prompts (Elicit + Aggregation)
# ==============================================================================
from .v2_execution import (
    build_elicit_prompt,
    build_aggregation_prompt,
    build_sql_evolve_prompt,  # Legacy
    SQL_ELICIT_SYSTEM,
    SQL_ELICIT_INSTRUCTIONS,
    SQL_AGGREGATION_SYSTEM,
    SQL_AGGREGATION_INSTRUCTIONS,
)

# ==============================================================================
# V3 Skeleton prompts (refactored: mutation + combined score/target)
# ==============================================================================
from .v3_skeleton import (
    build_mutation_prompt,
    build_score_and_target_prompt,
    parse_score_and_target,
    get_mutation_instruction,
    MUTATION_TARGETS,
    MUTATION_INSTRUCTIONS,
    MUTATION_INSTRUCTIONS_MODIFY,
    MUTATION_INSTRUCTIONS_ADD,
    SKELETON_KEYWORDS,
    GENERAL_TARGET,
    SQL_MUTATION_SYSTEM,
    SQL_MUTATION_TEMPLATE,
    SQL_SCORE_AND_TARGET_PROMPT,
)

# ==============================================================================
# Inference prompts (for model inference/evaluation - all variants)
# ==============================================================================
from .inference import (
    INPUT_PROMPT_TEMPLATE,
    build_inference_prompt,
)


__all__ = [
    # ===== V1 RSA prompts =====
    'build_rsa_aggregate_prompt',
    'aggregate_prompt',
    'RSA_SQL_SYSTEM',
    'RSA_SQL_INSTRUCTIONS',

    # ===== V2 Execution-Based prompts =====
    'build_elicit_prompt',
    'build_aggregation_prompt',
    'build_sql_evolve_prompt',
    'SQL_ELICIT_SYSTEM',
    'SQL_ELICIT_INSTRUCTIONS',
    'SQL_AGGREGATION_SYSTEM',
    'SQL_AGGREGATION_INSTRUCTIONS',

    # ===== V3 Skeleton prompts (refactored) =====
    'build_mutation_prompt',
    'build_score_and_target_prompt',
    'parse_score_and_target',
    'get_mutation_instruction',
    'MUTATION_TARGETS',
    'MUTATION_INSTRUCTIONS',
    'MUTATION_INSTRUCTIONS_MODIFY',
    'MUTATION_INSTRUCTIONS_ADD',
    'SKELETON_KEYWORDS',
    'GENERAL_TARGET',
    'SQL_MUTATION_SYSTEM',
    'SQL_MUTATION_TEMPLATE',
    'SQL_SCORE_AND_TARGET_PROMPT',

    # ===== Inference prompts =====
    'INPUT_PROMPT_TEMPLATE',
    'build_inference_prompt',
]
