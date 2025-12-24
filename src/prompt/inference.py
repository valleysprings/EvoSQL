"""
Inference prompts for SQL generation.

Used for initial SQL generation (elicit phase) across all variants.
System prompts are in system_prompts.py.
"""

from .system_prompts import (
    SQL_EXPERT_SYSTEM_ELICIT,
    SQL_EXPERT_SYSTEM_AGGREGATE,
    SQL_EXPERT_SYSTEM_CRITIC,
)

# ==============================================================================
# INPUT PROMPT TEMPLATE - Schema + Question (used by get_input_seq in preprocess)
# ==============================================================================

INPUT_PROMPT_TEMPLATE = '''Database: {db_engine}

Schema:
{db_details}

Question: {question}'''


# ==============================================================================
# ELICIT PROMPT - Used by V1, V2, V3 for initial SQL generation
# ==============================================================================

def build_elicit_prompt(question: str) -> str:
    """
    Build prompt for initial SQL generation (elicit phase).

    Used by ALL variants (V1, V2, V3) for round 0.

    Args:
        question: Problem statement with database schema (orig_prompt)

    Returns:
        Formatted user message string
    """
    return f"Generate a SQL query to answer the question based on the schema.\n\n{question}\n\nThink step by step, then output SQL in ```sql``` blocks."
