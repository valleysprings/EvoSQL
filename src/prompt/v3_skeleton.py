"""
Skeleton-based Mutation Prompts for SQL Generation

Key ideas:
1. Extract SQL skeleton after round 0
2. Mutation focuses on specific parts (WHERE, JOIN, SELECT, etc.)
3. LLM judge provides confidence score
4. No gold answer leakage - only syntax check
"""

from typing import List, Dict, Any, Optional


# ==============================================================================
# SKELETON EXTRACTION PROMPT
# ==============================================================================
SKELETON_EXTRACT_PROMPT = """You are a SQL expert. Given the following SQL query, extract its structural skeleton.

A skeleton should:
1. Keep the overall structure (SELECT, FROM, JOIN, WHERE, GROUP BY, ORDER BY, etc.)
2. Replace specific values/conditions with placeholders like [CONDITION], [VALUE], [COLUMN]
3. Preserve table names and join relationships

Example:
Original: SELECT name, age FROM users WHERE age > 25 AND city = 'NYC' ORDER BY age DESC
Skeleton: SELECT [COLUMNS] FROM users WHERE [CONDITIONS] ORDER BY [ORDER]

SQL Query:
```sql
{sql}
```

Extract the skeleton and identify the mutable parts:
"""


# ==============================================================================
# MUTATION PROMPT - Generate variants focusing on different parts
# ==============================================================================
SQL_MUTATION_SYSTEM = """You are a SQL expert. You are given:
1. A database schema and question
2. A SQL skeleton (structural template)
3. Previous candidate that follows this skeleton

Your task: Generate an IMPROVED SQL query by modifying specific parts of the skeleton.
Focus on the specified mutation target."""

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
- If "WHERE": Focus on improving WHERE conditions, filters, comparisons
- If "SELECT": Focus on column selection, aggregations, DISTINCT
- If "FROM_JOIN": Focus on join types, join conditions, table relationships
- If "GROUP_ORDER": Focus on ordering, grouping, HAVING clauses
- If "GENERAL": Make any improvements you see fit

Instructions:
1. Keep the skeleton structure intact
2. Only modify the specified target area
3. Ensure the query is syntactically correct
4. Think step by step about what could be improved

Output your improved SQL in ```sql ``` tags.
"""


# ==============================================================================
# VERIFIER PROMPT - LLM judges query correctness
# ==============================================================================
SQL_VERIFIER_PROMPT = """You are a SQL expert evaluating query correctness.

Database Schema and Question:
{question}

SQL Query to evaluate:
```sql
{sql}
```

Execution Status: {exec_status}

Evaluate this query on the following criteria (1-10 each):

1. **SYNTAX** (1-10): Is the SQL syntactically correct for SQLite?
2. **SCHEMA** (1-10): Does it use correct table and column names from the schema?
3. **LOGIC** (1-10): Does the query logic match what the question asks?
   - Are the JOIN conditions correct?
   - Are the WHERE conditions appropriate?
   - Are the aggregations/groupings correct?
4. **COMPLETENESS** (1-10): Does it answer the FULL question without missing parts?

Output ONLY in this exact format:
```
SYNTAX: [score]
SCHEMA: [score]
LOGIC: [score]
COMPLETENESS: [score]
CONFIDENCE: [overall 1-10]
ISSUES: [brief list of issues, or "None"]
```
"""


# ==============================================================================
# AGGREGATION WITH CONFIDENCE - Select best based on confidence scores
# ==============================================================================
SQL_AGGREGATE_WITH_CONFIDENCE = """You are a SQL expert. You are given multiple candidate SQL queries with their confidence scores.

Database Schema and Question:
{question}

Candidates with scores:
{candidates_with_scores}

Your task:
1. Analyze each candidate's strengths and weaknesses
2. Consider the confidence scores but also use your own judgment
3. Produce the BEST SQL query, either by selecting the best candidate or combining ideas

Output your final SQL in ```sql ``` tags, followed by your reasoning.
"""


# ==============================================================================
# Prompt Building Functions
# ==============================================================================

def build_skeleton_extract_prompt(sql: str) -> str:
    """Build prompt to extract SQL skeleton."""
    return SKELETON_EXTRACT_PROMPT.format(sql=sql)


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
        mutation_target: One of "WHERE", "SELECT", "JOIN", "ORDER/GROUP", "GENERAL"
    """
    return SQL_MUTATION_SYSTEM + "\n" + SQL_MUTATION_TEMPLATE.format(
        question=question,
        skeleton=skeleton,
        previous_sql=previous_sql,
        mutation_target=mutation_target
    )


def build_verifier_prompt(
    question: str,
    sql: str,
    exec_status: str = "Not executed"
) -> str:
    """
    Build prompt for verifier scoring.

    Args:
        question: Original problem with schema
        sql: SQL query to evaluate
        exec_status: Execution status (e.g., "SYNTAX OK, 5 rows returned")
    """
    return SQL_VERIFIER_PROMPT.format(
        question=question,
        sql=sql,
        exec_status=exec_status
    )


def build_aggregate_with_confidence_prompt(
    question: str,
    candidates_with_scores: List[Dict[str, Any]]
) -> str:
    """
    Build aggregation prompt with confidence scores.

    Args:
        question: Original problem with schema
        candidates_with_scores: List of dicts with 'sql', 'confidence', 'exec_status'
    """
    # Format candidates
    parts = []
    for i, cand in enumerate(candidates_with_scores, 1):
        sql = cand.get('sql', '').strip()
        confidence = cand.get('confidence', 'N/A')
        exec_status = cand.get('exec_status', 'Unknown')

        parts.append(f"---- Candidate {i} ----")
        parts.append(f"Confidence Score: {confidence}/10")
        parts.append(f"Execution: {exec_status}")
        parts.append(f"```sql\n{sql}\n```\n")

    candidates_text = "\n".join(parts)

    return SQL_AGGREGATE_WITH_CONFIDENCE.format(
        question=question,
        candidates_with_scores=candidates_text
    )


# ==============================================================================
# Mutation Targets for Different SQL Parts
# ==============================================================================
MUTATION_TARGETS = [
    "SELECT",       # Column selection, aliases
    "FROM",         # Table selection
    "JOIN",         # JOIN type (INNER/LEFT/RIGHT) and conditions
    "WHERE",        # Filter conditions
    "GROUP_BY",     # GROUP BY columns
    "HAVING",       # Post-aggregation filter
    "ORDER_BY",     # Sorting columns and direction
    "LIMIT",        # Row limit
    "AGGREGATION",  # COUNT, SUM, AVG, MAX, MIN functions
    "DISTINCT",     # DISTINCT usage
    "SUBQUERY",     # Subquery structure and logic
    "NONE",         # No mutation needed - query is good enough
]

MUTATION_INSTRUCTIONS = {
    "SELECT": "Focus on: column selection and aliases. Check if correct columns are selected.",
    "FROM": "Focus on: table selection. Check if correct tables are used.",
    "JOIN": "Focus on: join types (INNER/LEFT/RIGHT/FULL), join conditions (ON clause correctness).",
    "WHERE": "Focus on: filter conditions, comparisons (=, <, >, !=), IN/NOT IN, LIKE patterns, NULL checks.",
    "GROUP_BY": "Focus on: GROUP BY columns. Ensure all non-aggregated columns in SELECT are in GROUP BY.",
    "HAVING": "Focus on: HAVING conditions for post-aggregation filtering.",
    "ORDER_BY": "Focus on: ORDER BY columns and direction (ASC/DESC).",
    "LIMIT": "Focus on: LIMIT value correctness.",
    "AGGREGATION": "Focus on: aggregation functions (COUNT, SUM, AVG, MAX, MIN). Check correct usage and placement.",
    "DISTINCT": "Focus on: DISTINCT keyword usage. Add or remove DISTINCT as needed.",
    "SUBQUERY": "Focus on: subquery structure, placement (WHERE/FROM/SELECT), and logic.",
    "NONE": "The query looks correct. No mutation needed.",
}


# ==============================================================================
# TARGET SELECTION PROMPT - LLM decides which part to mutate
# ==============================================================================
TARGET_SELECTION_PROMPT = """You are a SQL expert. Analyze the following SQL query and decide which part (if any) needs improvement.

Database Schema and Question:
{question}

Current SQL Query:
```sql
{sql}
```
Execution Status: {exec_status}

Available mutation targets:
{targets_list}

Instructions:
1. Carefully analyze if the SQL correctly answers the question
2. If the query is correct and complete, select "NONE"
3. If improvement is needed, select the MOST important target to fix

Output ONLY the target name (one of the options above), nothing else.
Example output: WHERE
"""


def build_target_selection_prompt(
    question: str,
    sql: str,
    exec_status: str,
    available_targets: list = None
) -> str:
    """Build prompt for LLM to select mutation target."""
    if available_targets is None:
        available_targets = MUTATION_TARGETS

    targets_list = "\n".join([f"- {t}: {MUTATION_INSTRUCTIONS.get(t, '')}" for t in available_targets])

    return TARGET_SELECTION_PROMPT.format(
        question=question,
        sql=sql,
        exec_status=exec_status,
        targets_list=targets_list
    )


def parse_target_selection(response: str) -> str:
    """Parse LLM response to extract selected target."""
    response = response.strip().upper()

    # Direct match
    for target in MUTATION_TARGETS:
        if target in response:
            return target

    # Default to NONE if can't parse
    return "NONE"


def get_mutation_targets_for_iteration(iteration: int, total_iterations: int) -> List[str]:
    """
    Get mutation targets for a specific iteration.
    (Deprecated - now LLM selects targets dynamically)
    """
    # Return all targets except NONE for LLM to choose from
    return [t for t in MUTATION_TARGETS if t != "NONE"]


def parse_verifier_score(response: str) -> Dict[str, Any]:
    """
    Parse verifier score from LLM response.

    Returns:
        Dict with 'syntax', 'schema', 'logic', 'completeness', 'confidence', 'issues'
    """
    import re

    result = {
        'syntax': 5,
        'schema': 5,
        'logic': 5,
        'completeness': 5,
        'confidence': 5,
        'issues': ''
    }

    patterns = {
        'syntax': r'SYNTAX:\s*(\d+)',
        'schema': r'SCHEMA:\s*(\d+)',
        'logic': r'LOGIC:\s*(\d+)',
        'completeness': r'COMPLETENESS:\s*(\d+)',
        'confidence': r'CONFIDENCE:\s*(\d+)',
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            try:
                result[key] = min(10, max(1, int(match.group(1))))
            except ValueError:
                pass

    # Extract issues
    issues_match = re.search(r'ISSUES:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
    if issues_match:
        result['issues'] = issues_match.group(1).strip()

    return result
