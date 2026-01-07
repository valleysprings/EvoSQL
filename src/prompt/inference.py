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
# INPUT PROMPT TEMPLATE - Schema + Question ONLY (no generation instructions)
# Used by get_input_seq in preprocess to build the base prompt
# ==============================================================================

INPUT_PROMPT_TEMPLATE = '''Database: {db_engine}

Schema:
{db_details}

Question: {question}'''


# ==============================================================================
# GENERATION INSTRUCTIONS - Shared instruction template for SQL generation
# ==============================================================================

GENERATION_INSTRUCTIONS = '''Think step by step, then output your final SQL in ```sql``` blocks like this:

```sql
SELECT column FROM table WHERE condition;
```'''


# ==============================================================================
# ELICIT PROMPT - Used by ALL variants for initial SQL generation
# Wraps INPUT_PROMPT_TEMPLATE output with generation instructions
# ==============================================================================

def build_elicit_prompt(question: str) -> str:
    """
    Build prompt for initial SQL generation (elicit phase).

    Used by ALL variants (single-turn and multi-turn) for SQL generation.
    The `question` parameter is the output of INPUT_PROMPT_TEMPLATE
    (schema + question), and this function adds generation instructions.

    Args:
        question: Problem statement with database schema (from INPUT_PROMPT_TEMPLATE)

    Returns:
        Formatted user message string with generation instructions
    """
    return f"""{question}

{GENERATION_INSTRUCTIONS}"""
