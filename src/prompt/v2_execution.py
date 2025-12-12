"""
Self-Evolve prompts for SQL generation.

Distinct prompts for:
1. Initial elicit (first round) - generate SQL from scratch
2. Aggregation (subsequent rounds) - refine based on candidates with execution-based confidence
"""

# ==============================================================================
# ELICIT PROMPT (First Round) - Generate SQL from scratch
# ==============================================================================
SQL_ELICIT_SYSTEM = (
    "You are a data science expert. Below, you are provided with a database schema "
    "and a natural language question. Your task is to understand the schema and "
    "generate a valid SQL query to answer the question."
)

SQL_ELICIT_INSTRUCTIONS = """
Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.
- Note that while the reasoning process and SQL query need to be enclosed within <think> </think> and <answer> </answer> tags respectively, this should not affect the quality of the SQL generation.
- The answer must contain the SQL query within ```sql ``` tags.

IMPORTANT - Pay attention to column data types in the schema:
- `text` columns need quotes: WHERE col = 'value'
- `integer` columns should NOT have quotes: WHERE col = 123
- `text` columns storing numeric strings (e.g., '01', '02') must use quotes to preserve leading zeros

Output Format:
In your answer, please enclose the generated SQL query in a code block:
```sql
-- Your SQL query
```

Take a deep breath and think step by step to find the correct SQL query.
"""


# ==============================================================================
# AGGREGATION PROMPT (Subsequent Rounds) - Refine based on candidates
# ==============================================================================
SQL_AGGREGATION_SYSTEM = (
    "You are a SQL expert tasked with improving SQL queries. "
    "You are given a database schema, a natural language question, and several candidate SQL queries. "
    "Each candidate has been executed against the database - some may have syntax errors or return empty results. "
    "Your task is to analyze these candidates and produce an improved SQL query."
)

SQL_AGGREGATION_INSTRUCTIONS = """
Instructions:
- Candidates marked [SYNTAX ERROR] have invalid SQL syntax - learn from their mistakes
- Candidates marked [EMPTY RESULT] executed but returned no rows - they may have overly restrictive conditions
- Candidates marked [HAS RESULT: N rows] successfully returned data - these are more likely correct
- Candidates marked [TIMEOUT] took too long - they may have inefficient queries
- Prefer candidates that executed successfully and returned results
- Identify common patterns among successful candidates
- Fix syntax errors and logic issues from failed candidates
- Make sure to follow the output format with ```sql ``` tags

Output Format:
```sql
-- Your improved SQL query
```

Now analyze the candidates and provide an improved SQL query.
"""


def build_elicit_prompt(question: str) -> str:
    """
    Build prompt for initial SQL generation (first round).

    Args:
        question: Problem statement with database schema

    Returns:
        Formatted prompt string
    """
    return f"{SQL_ELICIT_SYSTEM}\n\n{question}\n{SQL_ELICIT_INSTRUCTIONS}"


def build_aggregation_prompt(question: str, candidates_with_exec_info: list) -> str:
    """
    Build aggregation prompt for subsequent rounds.

    Args:
        question: Original problem statement (with database schema)
        candidates_with_exec_info: List of dicts with keys:
            - sql: SQL query string
            - syntax_valid: bool
            - has_result: bool
            - num_rows: int (if has_result)
            - error_msg: str (if syntax error)
            - timeout: bool

    Returns:
        Formatted prompt string
    """
    parts = [SQL_AGGREGATION_SYSTEM]
    parts.append(f"\n{question.strip()}\n")
    parts.append("\nCandidate SQL queries with execution results:\n")

    # Sort by execution success: has_result > syntax_valid > invalid
    def sort_key(c):
        if c.get('has_result'):
            return (2, c.get('num_rows', 0))
        elif c.get('syntax_valid'):
            return (1, 0)
        else:
            return (0, 0)

    sorted_candidates = sorted(candidates_with_exec_info, key=sort_key, reverse=True)

    for i, cand in enumerate(sorted_candidates, 1):
        sql_str = (cand.get('sql') or "").strip()

        # Build status tag
        if cand.get('timeout'):
            status = "[TIMEOUT]"
        elif not cand.get('syntax_valid'):
            error = cand.get('error_msg', 'unknown error')
            # Truncate long error messages
            if len(error) > 100:
                error = error[:100] + "..."
            status = f"[SYNTAX ERROR: {error}]"
        elif cand.get('has_result'):
            num_rows = cand.get('num_rows', '?')
            status = f"[HAS RESULT: {num_rows} rows]"
        else:
            status = "[EMPTY RESULT]"

        parts.append(f"---- Candidate {i} {status} ----\n{sql_str}\n")

    parts.append(SQL_AGGREGATION_INSTRUCTIONS)

    return "\n".join(parts)


# ==============================================================================
# Legacy function for backward compatibility
# ==============================================================================
def build_sql_evolve_prompt(question: str, candidate_answers: list) -> str:
    """
    Legacy function - wraps build_aggregation_prompt with default exec info.
    """
    candidates_with_exec_info = [
        {'sql': ans, 'syntax_valid': True, 'has_result': True, 'num_rows': -1}
        for ans in candidate_answers
    ]
    return build_aggregation_prompt(question, candidates_with_exec_info)
