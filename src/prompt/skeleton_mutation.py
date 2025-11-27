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
- If "JOIN": Focus on join types, join conditions, table relationships
- If "ORDER/GROUP": Focus on ordering, grouping, HAVING clauses
- If "GENERAL": Make any improvements you see fit

Instructions:
1. Keep the skeleton structure intact
2. Only modify the specified target area
3. Ensure the query is syntactically correct
4. Think step by step about what could be improved

Output your improved SQL in ```sql ``` tags.
"""


# ==============================================================================
# CONFIDENCE SCORING PROMPT - LLM judges its own confidence
# ==============================================================================
SQL_CONFIDENCE_PROMPT = """You are a SQL expert evaluating query quality.

Database Schema and Question:
{question}

SQL Query to evaluate:
```sql
{sql}
```

Execution Status: {exec_status}

Rate this query on the following criteria (1-10 each):
1. **Syntax Correctness**: Is the SQL syntactically valid?
2. **Schema Alignment**: Does it use correct table/column names from the schema?
3. **Logic Correctness**: Does the query logic match the question's intent?
4. **Completeness**: Does it answer the full question without missing parts?

Provide your evaluation in this exact format:
```
SYNTAX: [1-10]
SCHEMA: [1-10]
LOGIC: [1-10]
COMPLETENESS: [1-10]
CONFIDENCE: [1-10]  (overall confidence this is correct)
REASONING: [brief explanation]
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


def build_confidence_prompt(
    question: str,
    sql: str,
    exec_status: str = "Not executed"
) -> str:
    """
    Build prompt for confidence scoring.

    Args:
        question: Original problem with schema
        sql: SQL query to evaluate
        exec_status: Execution status (e.g., "SYNTAX OK, 5 rows returned")
    """
    return SQL_CONFIDENCE_PROMPT.format(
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
MUTATION_TARGETS = ["WHERE", "SELECT", "JOIN", "ORDER/GROUP", "GENERAL"]


def get_mutation_targets_for_iteration(iteration: int, total_iterations: int) -> List[str]:
    """
    Get mutation targets for a specific iteration.

    Strategy:
    - Early iterations: Focus on specific parts (WHERE, SELECT, JOIN)
    - Later iterations: GENERAL improvements
    """
    if iteration < total_iterations // 2:
        # Early: rotate through specific targets
        target_idx = iteration % (len(MUTATION_TARGETS) - 1)  # Exclude GENERAL
        return [MUTATION_TARGETS[target_idx]]
    else:
        # Later: general improvements
        return ["GENERAL"]


def parse_confidence_score(response: str) -> Dict[str, Any]:
    """
    Parse confidence score from LLM response.

    Returns:
        Dict with 'syntax', 'schema', 'logic', 'completeness', 'confidence', 'reasoning'
    """
    import re

    result = {
        'syntax': 5,
        'schema': 5,
        'logic': 5,
        'completeness': 5,
        'confidence': 5,
        'reasoning': ''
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
                result[key] = int(match.group(1))
            except ValueError:
                pass

    # Extract reasoning
    reasoning_match = re.search(r'REASONING:\s*(.+?)(?:\n\n|$)', response, re.DOTALL)
    if reasoning_match:
        result['reasoning'] = reasoning_match.group(1).strip()

    return result
