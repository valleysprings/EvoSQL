"""
RSA (Random Sample Aggregation) prompts for Self-Evolve.

Used in RSA baseline variant for aggregating candidate solutions.
"""

from typing import List


# ==============================================================================
# RSA AGGREGATION PROMPT - Aggregate multiple candidates
# ==============================================================================

RSA_SQL_SYSTEM = (
    "You are a data science expert. Below, you are provided with a database schema and a natural language question. "
    "You are also given several candidate SQL queries that attempt to answer the question. "
    "Some candidates may be incorrect or contain errors. "
    "Carefully analyze each candidate, identify their strengths and weaknesses, and aggregate the useful ideas "
    "to produce a single, high-quality SQL query. "
    "If candidates disagree, reason about which approach is correct based on the database schema and question requirements."
)

RSA_SQL_INSTRUCTIONS = """
Instructions:
- Analyze each candidate carefully
- Identify common patterns and differences
- Consider which approach best matches the question requirements
- Generate an improved SQL query that combines the best ideas
- Make sure to follow the output format with ```sql ``` tags

Now provide an improved and correct SQL query with your reasoning.
"""

def build_rsa_aggregate_prompt(
    question: str,
    candidate_answers: List[str],
) -> str:
    """
    Build RSA aggregation prompt from question and candidate solutions.

    Args:
        question: Original problem statement (with database schema for SQL)
        candidate_answers: List of candidate solutions

    Returns:
        Formatted aggregation prompt string
    """
    parts = []
    parts.append(RSA_SQL_SYSTEM)
    parts.append("\n" + question.strip() + "\n")
    parts.append("\nCandidate SQL queries (may contain mistakes):\n")
    for i, ans in enumerate(candidate_answers, 1):
        ans_str = (ans or "").strip()
        parts.append(f"---- Candidate {i} ----\n{ans_str}\n")
    parts.append(RSA_SQL_INSTRUCTIONS)

    return "\n".join(parts)


# Legacy alias for backward compatibility
aggregate_prompt = build_rsa_aggregate_prompt
