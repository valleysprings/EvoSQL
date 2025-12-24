"""
Repair Prompt Templates

Templates for targeted SQL repair based on detected errors.
"""

from typing import List, Dict
from ..detector.data_gen.error_types import ClauseType, ClauseError, DetectionResult


# ==============================================================================
# System Prompts
# ==============================================================================

REPAIR_SYSTEM_PROMPT = """You are a SQL repair expert. Your task is to fix specific errors in SQL queries.

Rules:
1. ONLY fix the identified errors - do not change other parts of the query
2. Preserve the overall structure of the query
3. Make minimal changes to fix the error
4. Ensure the repaired query is syntactically correct"""


# ==============================================================================
# Clause-Specific Repair Templates
# ==============================================================================

REPAIR_TEMPLATES = {
    ClauseType.SELECT: """Fix the SELECT clause error.

Error: {error_description}
Original SELECT: {original}
Suggested fix: {suggested}

Guidelines for SELECT fixes:
- If columns are missing, add them
- If columns are wrong, replace with correct ones
- If aggregation is wrong, use the correct function (COUNT, SUM, AVG, etc.)
- If DISTINCT is needed, add it
- Preserve column aliases if they exist""",

    ClauseType.FROM: """Fix the FROM clause error.

Error: {error_description}
Original FROM: {original}
Suggested fix: {suggested}

Guidelines for FROM fixes:
- Use the correct table name(s)
- Preserve table aliases
- Do not add unnecessary tables""",

    ClauseType.WHERE: """Fix the WHERE clause error.

Error: {error_description}
Original WHERE: {original}
Suggested fix: {suggested}

Guidelines for WHERE fixes:
- For operator errors: use >= for "at least", <= for "at most", > for "more than", = for "exactly"
- For value errors: use the correct string/number values
- For logic errors: check AND vs OR usage
- For missing conditions: add the required filter
- Preserve existing correct conditions""",

    ClauseType.JOIN: """Fix the JOIN clause error.

Error: {error_description}
Original JOIN: {original}
Suggested fix: {suggested}

Guidelines for JOIN fixes:
- Use the correct JOIN type (INNER, LEFT, RIGHT)
- Ensure join conditions reference correct columns
- Match foreign key relationships from schema""",

    ClauseType.GROUP_BY: """Fix the GROUP BY clause error.

Error: {error_description}
Original GROUP BY: {original}
Suggested fix: {suggested}

Guidelines for GROUP BY fixes:
- Include all non-aggregated columns from SELECT
- Use correct column names
- Remove GROUP BY if not needed""",

    ClauseType.HAVING: """Fix the HAVING clause error.

Error: {error_description}
Original HAVING: {original}
Suggested fix: {suggested}

Guidelines for HAVING fixes:
- HAVING should filter on aggregated values
- Use correct aggregation function
- Check comparison operator""",

    ClauseType.ORDER_BY: """Fix the ORDER BY clause error.

Error: {error_description}
Original ORDER BY: {original}
Suggested fix: {suggested}

Guidelines for ORDER BY fixes:
- ASC for ascending (smallest first, A-Z)
- DESC for descending (largest first, Z-A)
- Check if sorting column is correct""",

    ClauseType.LIMIT: """Fix the LIMIT clause error.

Error: {error_description}
Original LIMIT: {original}
Suggested fix: {suggested}

Guidelines for LIMIT fixes:
- Use correct number
- Add LIMIT if "top N" or "first N" is mentioned
- Remove LIMIT if all results are needed""",
}


# ==============================================================================
# Main Repair Prompt Builder
# ==============================================================================

REPAIR_USER_TEMPLATE = """Question: {question}

Database Schema:
{schema}

Original SQL (with errors):
```sql
{sql}
```

Detected Errors:
{error_report}

{clause_specific_instructions}

Your task: Fix ONLY the identified errors. Keep everything else unchanged.

Output the repaired SQL in ```sql ``` tags:"""


def build_repair_prompt(
    question: str,
    schema: str,
    sql: str,
    detection_result: DetectionResult,
) -> str:
    """
    Build repair prompt based on detected errors.

    Args:
        question: Natural language question
        schema: Database schema
        sql: Original SQL with errors
        detection_result: Detection result with clause errors

    Returns:
        Formatted repair prompt
    """
    # Format error report
    error_report = detection_result.to_repair_prompt()

    # Build clause-specific instructions
    clause_instructions = []
    for error in detection_result.clause_errors:
        template = REPAIR_TEMPLATES.get(error.clause, "")
        if template:
            instruction = template.format(
                error_description=error.description,
                original=error.original,
                suggested=error.suggested,
            )
            clause_instructions.append(instruction)

    clause_specific = "\n\n".join(clause_instructions) if clause_instructions else ""

    return REPAIR_USER_TEMPLATE.format(
        question=question,
        schema=schema,
        sql=sql,
        error_report=error_report,
        clause_specific_instructions=clause_specific,
    )


def build_multi_error_prompt(
    question: str,
    schema: str,
    sql: str,
    errors: List[ClauseError],
    priority_order: List[ClauseType] = None,
) -> str:
    """
    Build prompt for repairing multiple errors with priority.

    By default, repairs in this order:
    1. FROM (table selection)
    2. JOIN (relationships)
    3. WHERE (filtering)
    4. SELECT (columns)
    5. GROUP BY, HAVING, ORDER BY, LIMIT
    """
    if priority_order is None:
        priority_order = [
            ClauseType.FROM,
            ClauseType.JOIN,
            ClauseType.WHERE,
            ClauseType.SELECT,
            ClauseType.GROUP_BY,
            ClauseType.HAVING,
            ClauseType.ORDER_BY,
            ClauseType.LIMIT,
        ]

    # Sort errors by priority
    def get_priority(error: ClauseError) -> int:
        try:
            return priority_order.index(error.clause)
        except ValueError:
            return len(priority_order)

    sorted_errors = sorted(errors, key=get_priority)

    # Build step-by-step instructions
    steps = []
    for i, error in enumerate(sorted_errors, 1):
        template = REPAIR_TEMPLATES.get(error.clause, "Fix the {clause} error.")
        instruction = template.format(
            error_description=error.description,
            original=error.original,
            suggested=error.suggested,
            clause=error.clause.value,
        )
        steps.append(f"Step {i}: {instruction}")

    step_instructions = "\n\n".join(steps)

    prompt = f"""Question: {question}

Database Schema:
{schema}

Original SQL (with errors):
```sql
{sql}
```

This SQL has {len(errors)} error(s) to fix. Fix them in order:

{step_instructions}

Output the fully repaired SQL in ```sql ``` tags:"""

    return prompt


# ==============================================================================
# Specialized Prompts for Common Error Patterns
# ==============================================================================

OPERATOR_FIX_PROMPT = """The WHERE clause uses the wrong comparison operator.

Question context: "{question_fragment}"
- "at least N" → use >=
- "at most N" → use <=
- "more than N" → use >
- "less than N" → use <
- "exactly N" → use =

Current: {current_condition}
Fix to: {suggested_condition}"""


VALUE_FIX_PROMPT = """The WHERE clause uses wrong value(s).

Current values: {current_values}
Correct values: {correct_values}

Make sure string values are properly quoted with single quotes."""


AGGREGATION_FIX_PROMPT = """The SELECT clause uses wrong aggregation.

Question asks for: {question_intent}
- "how many" → COUNT()
- "total" or "sum of" → SUM()
- "average" → AVG()
- "highest/maximum" → MAX()
- "lowest/minimum" → MIN()

Current: {current_agg}
Fix to: {correct_agg}"""
