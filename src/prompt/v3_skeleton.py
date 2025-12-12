"""
Skeleton-based Prompts for SQL Generation (Refactored).

Core prompts:
1. Mutation prompt - generate SQL variants targeting specific parts
2. Score+Target prompt - combined scoring AND target selection (one vLLM call)

Skeleton extraction is done by rule-based function in skeleton_utils.py.
Parsing functions are in utils/parsing_utils.py.
"""

from typing import List, Dict, Any

# Import shared constants and parsing functions from centralized module
from utils.parsing_utils import (
    MUTATION_TARGETS,
    parse_score_and_target,
    extract_sql_from_response,
    extract_skeleton,
    get_exec_status_string,
)

# GENERAL is a fallback, not a selectable target
GENERAL_TARGET = "GENERAL"

# Instructions when the clause EXISTS in skeleton (modify)
MUTATION_INSTRUCTIONS_MODIFY = {
    "SELECT": "MODIFY the SELECT clause: fix column selection, aliases, or expressions.",
    "FROM": "MODIFY the FROM clause: fix table selection or table aliases.",
    "JOIN": "MODIFY the JOIN: fix join type (INNER/LEFT/RIGHT), join conditions, or add/remove joins.",
    "WHERE": "MODIFY the WHERE clause: fix filter conditions, comparisons, or logical operators.",
    "GROUP_BY": "MODIFY the GROUP BY: fix grouping columns to match non-aggregated SELECT columns.",
    "HAVING": "MODIFY the HAVING clause: fix post-aggregation filter conditions.",
    "ORDER_BY": "MODIFY the ORDER BY: fix sorting columns or direction (ASC/DESC).",
    "LIMIT": "MODIFY the LIMIT: fix the row limit value.",
    "AGGREGATION": "MODIFY aggregation functions: fix COUNT/SUM/AVG/MAX/MIN usage.",
    "DISTINCT": "MODIFY DISTINCT usage: add or remove DISTINCT as needed.",
    "SUBQUERY": "MODIFY the subquery: fix its structure, placement, or logic.",
    "GENERAL": "Make any improvements you see fit.",
    "NONE": "No changes needed.",
}

# Instructions when the clause is MISSING from skeleton (add)
MUTATION_INSTRUCTIONS_ADD = {
    "SELECT": "The SELECT clause needs fixing: ensure correct columns are selected.",
    "FROM": "The FROM clause needs fixing: ensure correct tables are used.",
    "JOIN": "ADD a JOIN clause: the query may need to join additional tables.",
    "WHERE": "ADD a WHERE clause: the query is missing necessary filter conditions.",
    "GROUP_BY": "ADD a GROUP BY clause: the query uses aggregation but lacks grouping.",
    "HAVING": "ADD a HAVING clause: add post-aggregation filtering.",
    "ORDER_BY": "ADD an ORDER BY clause: the results need to be sorted.",
    "LIMIT": "ADD a LIMIT clause: the results need to be limited.",
    "AGGREGATION": "ADD aggregation: use COUNT/SUM/AVG/MAX/MIN functions.",
    "DISTINCT": "ADD DISTINCT: remove duplicate results.",
    "SUBQUERY": "ADD a subquery: the logic requires a nested query.",
    "GENERAL": "Make any improvements you see fit.",
    "NONE": "No changes needed.",
}

# Mapping from target to skeleton keywords for detection
SKELETON_KEYWORDS = {
    "SELECT": ["SELECT"],
    "FROM": ["FROM"],
    "JOIN": ["JOIN"],
    "WHERE": ["WHERE"],
    "GROUP_BY": ["GROUP BY"],
    "HAVING": ["HAVING"],
    "ORDER_BY": ["ORDER BY"],
    "LIMIT": ["LIMIT"],
    "AGGREGATION": ["AGGREGATION", "COUNT(", "SUM(", "AVG(", "MAX(", "MIN("],
    "DISTINCT": ["DISTINCT"],
    "SUBQUERY": ["SUBQUERY", "CONDITIONS WITH SUBQUERY"],
}


def get_mutation_instruction(target: str, skeleton: str) -> str:
    """
    Get appropriate mutation instruction based on whether target exists in skeleton.

    Args:
        target: Mutation target (e.g., "WHERE", "JOIN")
        skeleton: SQL skeleton string

    Returns:
        Instruction string (either "modify" or "add" version)
    """
    if target in ("GENERAL", "NONE"):
        return MUTATION_INSTRUCTIONS_MODIFY.get(target, "")

    # Check if target exists in skeleton
    keywords = SKELETON_KEYWORDS.get(target, [target])
    skeleton_upper = skeleton.upper()

    exists = any(kw.upper() in skeleton_upper for kw in keywords)

    if exists:
        return MUTATION_INSTRUCTIONS_MODIFY.get(target, "")
    else:
        return MUTATION_INSTRUCTIONS_ADD.get(target, "")


# Instructions for target selection prompt (shown to LLM)
MUTATION_INSTRUCTIONS = {
    "SELECT": "Fix column selection and aliases. Check if correct columns are selected.",
    "FROM": "Fix table selection. Check if correct tables are used.",
    "JOIN": "Fix or add joins: join types (INNER/LEFT/RIGHT), join conditions (ON clause).",
    "WHERE": "Fix or add WHERE: filter conditions, comparisons, IN/NOT IN, LIKE, NULL checks.",
    "GROUP_BY": "Fix or add GROUP BY. Ensure all non-aggregated SELECT columns are grouped.",
    "HAVING": "Fix or add HAVING for post-aggregation filtering.",
    "ORDER_BY": "Fix or add ORDER BY: sorting columns and direction (ASC/DESC).",
    "LIMIT": "Fix or add LIMIT value.",
    "AGGREGATION": "Fix or add aggregation functions (COUNT, SUM, AVG, MAX, MIN).",
    "DISTINCT": "Add or remove DISTINCT as needed.",
    "SUBQUERY": "Fix or add subquery: structure, placement (WHERE/FROM/SELECT), logic.",
    "NONE": "The query looks correct. No mutation needed.",
    # GENERAL is NOT a selectable target - it's only used as internal fallback
}


# ==============================================================================
# MUTATION PROMPT
# ==============================================================================
SQL_MUTATION_SYSTEM = """You are a SQL expert. You are given:
1. A database schema and question
2. A SQL skeleton (structural template)
3. Previous candidate that follows this skeleton

Your task: Generate an IMPROVED SQL query by modifying specific parts of the skeleton.
Focus on the specified mutation target.

IMPORTANT - Pay attention to column data types in the schema:
- `text` columns need quotes: WHERE col = 'value'
- `integer` columns should NOT have quotes: WHERE col = 123
- `text` columns storing numeric strings (e.g., '01', '02') must use quotes to preserve leading zeros"""

SQL_MUTATION_TEMPLATE = """
Database Schema and Question:
{question}

SQL Skeleton (structural template):
{skeleton}

Previous Candidate:
```sql
{previous_sql}
```

Mutation Target: {mutation_target}
{mutation_instruction}

Instructions:
1. Keep the skeleton structure intact
2. Only modify the specified target area
3. Ensure the query is syntactically correct
4. Think step by step about what could be improved

Output your improved SQL in ```sql ``` tags.
"""


def build_mutation_prompt(
    question: str,
    skeleton: str,
    previous_sql: str,
    mutation_target: str = "GENERAL"
) -> str:
    """
    Build mutation prompt for specific target.

    Args:
        question: Original problem with schema
        skeleton: SQL skeleton template
        previous_sql: Previous candidate SQL
        mutation_target: One of MUTATION_TARGETS
    """
    # Get context-aware instruction based on skeleton
    instruction = get_mutation_instruction(mutation_target, skeleton)

    return SQL_MUTATION_SYSTEM + "\n" + SQL_MUTATION_TEMPLATE.format(
        question=question,
        skeleton=skeleton,
        previous_sql=previous_sql,
        mutation_target=mutation_target,
        mutation_instruction=instruction
    )


# ==============================================================================
# COMBINED SCORE + TARGET SELECTION PROMPT
# ==============================================================================
SQL_SCORE_AND_TARGET_PROMPT = """You are a strict SQL expert evaluating query correctness.

Database Schema and Question:
{question}

SQL Query to evaluate:
```sql
{sql}
```

Execution Status: {exec_status}

## Evaluate the query STRICTLY (1-10 each)

**IMPORTANT: Be strict! Only give 10 when absolutely perfect. Most queries have subtle issues.**

1. **SYNTAX** (1-10): SQLite syntax correctness
   - 10: Perfect syntax, no issues at all
   - 7-9: Minor style issues but correct
   - 4-6: Has issues but may still run
   - 1-3: Syntax errors that prevent execution

2. **SCHEMA** (1-10): Correct table/column usage from the schema
   - 10: All tables and columns exactly match schema, perfect usage
   - 7-9: Correct but could use better column choices
   - 4-6: Some wrong column names or missing tables
   - 1-3: Major schema errors
   - **Check data types**: text columns need quotes ('value'), integers don't (123)

3. **LOGIC** (1-10): Does the logic correctly answer the question?
   - 10: Logic is EXACTLY what the question asks - perfect interpretation
   - 7-9: Logic is mostly correct but has minor interpretation issues
   - 4-6: Partially correct logic, missing key conditions or wrong joins
   - 1-3: Logic is fundamentally wrong or misunderstands the question
   - **Be critical**: Check JOIN conditions, WHERE filters, aggregations, ORDER BY, LIMIT

4. **COMPLETENESS** (1-10): Does it answer the FULL question?
   - 10: Returns exactly what's asked, nothing more, nothing less
   - 7-9: Answers most of the question
   - 4-6: Missing some required parts (columns, conditions, etc.)
   - 1-3: Incomplete answer

## Decide mutation target

Select which part needs the MOST improvement:
{targets_list}

Only select "NONE" if ALL four scores are 9 or above.

Output ONLY in this exact format:
```
SYNTAX: [score]
SCHEMA: [score]
LOGIC: [score]
COMPLETENESS: [score]
ISSUES: [specific issues found, or "None" only if all scores are 9+]
TARGET: [mutation target]
```
"""


def build_score_and_target_prompt(
    question: str,
    sql: str,
    exec_status: str = "Not executed",
    available_targets: list = None
) -> str:
    """
    Build combined prompt for scoring AND target selection (one vLLM call).

    Args:
        question: Original problem with schema
        sql: SQL query to evaluate
        exec_status: Execution status
        available_targets: List of mutation targets

    Returns:
        Formatted prompt
    """
    if available_targets is None:
        available_targets = MUTATION_TARGETS  # GENERAL is not in the list anymore

    targets_list = "\n".join([f"- {t}: {MUTATION_INSTRUCTIONS.get(t, '')}" for t in available_targets])

    return SQL_SCORE_AND_TARGET_PROMPT.format(
        question=question,
        sql=sql,
        exec_status=exec_status,
        targets_list=targets_list
    )


# parse_score_and_target is now imported from utils.parsing_utils
