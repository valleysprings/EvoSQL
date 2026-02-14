"""
Critic Prompt Templates and Constants.

Contains only raw templates and constants - no logic.
Prompt building functions are in base/critic.py.
Router templates (experience mode) are in prompt/router.py.
"""

# ==============================================================================
# MUTATION TARGETS AND INSTRUCTIONS
# ==============================================================================

MUTATION_TARGETS = [
    "SELECT", "FROM", "JOIN", "WHERE", "GROUP_BY", "HAVING",
    "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY", "NONE"
]

MUTATION_INSTRUCTIONS = {
    "SELECT": "Fix the SELECT clause: add missing columns, remove wrong columns, or fix expressions/aliases.",
    "FROM": "Fix the FROM clause: add missing tables, remove unnecessary tables, or fix table aliases.",
    "JOIN": "Fix JOINs: add missing joins, remove unnecessary joins, fix join type (INNER/LEFT/RIGHT), or fix ON conditions.",
    "WHERE": "Fix the WHERE clause: add missing conditions, remove wrong/extra conditions, or fix filter logic.",
    "GROUP_BY": "Fix GROUP BY: add missing grouping, remove unnecessary grouping, ensure non-aggregated SELECT columns are grouped.",
    "HAVING": "Fix HAVING: add post-aggregation filter, remove wrong filter, or fix conditions.",
    "ORDER_BY": "Fix ORDER BY: add sorting, remove unnecessary sorting, or fix sort direction (ASC/DESC).",
    "LIMIT": "Fix LIMIT: add limit, remove limit, or fix the limit value.",
    "AGGREGATION": "Fix aggregation: add COUNT/SUM/AVG/MAX/MIN, remove wrong aggregation, or fix function usage.",
    "DISTINCT": "Fix DISTINCT: add DISTINCT if needed to remove duplicates, or remove DISTINCT if causing wrong results.",
    "SUBQUERY": "Fix subquery: add needed subquery, remove unnecessary subquery, or fix subquery structure/logic.",
    "GENERAL": "Make any necessary improvements: add, modify, or remove SQL parts as needed.",
    "NONE": "The query looks correct. No changes needed.",
}

# ==============================================================================
# SCORING PROMPT TEMPLATE
# ==============================================================================

SCORE_AND_TARGET_TEMPLATE = """Evaluate this SQL query step by step.

{question}

SQL to evaluate:
```sql
{sql}
```

Execution: {exec_status}

## Step 1: Decompose the question into specific requirements
List each requirement the question asks for (e.g., "filter by age > 25", "return user name", "count per group").

## Step 2: Check SQL against each requirement
For each requirement, verify whether the SQL correctly implements it.

## Step 3: Score using these strict rubrics (0-10 each)

**alignment** (question→SQL semantic alignment):
- 10: Every requirement is correctly mapped to SQL
- 7-8: Most requirements correct, 1 minor omission or extra output
- 4-6: Missing a key requirement, or answering a different question
- 0-3: SQL is unrelated to the question

**schema** (table/column/type correctness):
- 10: All tables, columns, types perfectly correct
- 7-8: Minor issue (e.g., suboptimal column choice but still works)
- ≤6: Wrong column name used
- ≤5: Text column missing quotes or int column with quotes
- ≤4: Wrong table name or missing table

**logic** (JOIN/WHERE/GROUP BY/aggregation correctness):
- 10: All clauses logically correct
- 7-8: Minor logic issue (e.g., ASC vs DESC)
- ≤6: Wrong JOIN condition
- ≤5: Missing required WHERE filter
- ≤4: Wrong aggregation function or missing GROUP BY

**completeness** (output fully answers the question):
- 10: Output exactly matches what the question asks
- 7-8: Mostly complete, minor extra or missing info
- ≤7: Unnecessary extra columns in output
- ≤6: Missing LIMIT/OFFSET when needed
- ≤5: Missing required output columns

Important: Most SQL queries have issues. Scores of 5-8 are normal. Only give 9-10 for truly correct SQL. Execution success does NOT mean the logic is correct.

## Mutation Targets (can select multiple)
{targets_list}

## Output
```json
{{
  "reasoning": "<step-by-step: list requirements, check each, explain deductions>",
  "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
  "issues": "<specific fix needed, or 'none' if correct>",
  "target": "<target(s), e.g. 'SELECT' or 'SELECT, AGGREGATION', or 'NONE' if all scores >= 8>"
}}
```
"""
