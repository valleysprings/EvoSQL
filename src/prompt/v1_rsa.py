"""
RSA (Random Sample Aggregation) prompts for Self-Evolve.

Used in RSA baseline variant for aggregating candidate solutions.

NOTE: SQL_EXPERT_SYSTEM from inference.py should be used as the system prompt by the caller.
"""

from typing import List


# ==============================================================================
# RSA AGGREGATION PROMPT - Aggregate multiple candidates
# NOTE: SQL_EXPERT_SYSTEM should be used as system prompt by the caller
# The role prompt below should NOT contain "You are..." content
# ==============================================================================

RSA_SQL_TASK = '''Analyze these candidate SQL queries and generate a correct, improved version.'''

RSA_SQL_INSTRUCTIONS = """
Compare the candidates:
- Identify which approaches are correct vs incorrect
- Combine the best ideas from multiple candidates
- Fix any errors found

Output your improved SQL in ```sql``` tags."""

def build_rsa_aggregate_prompt(
    question: str,
    candidate_answers: List[str],
) -> str:
    """
    Build RSA aggregation prompt from question and candidate solutions.

    NOTE: The caller should use SQL_EXPERT_SYSTEM as the system prompt.
    This function builds the user/role message content only.

    Args:
        question: Original problem statement (with database schema for SQL).
                  Should NOT include INPUT_PROMPT_TEMPLATE instructions to avoid duplication.
        candidate_answers: List of candidate solutions

    Returns:
        Formatted user message string (no system prompt content)
    """
    parts = []
    parts.append(RSA_SQL_TASK)
    parts.append("\n" + question.strip() + "\n")
    parts.append("\nCandidate SQL queries (may contain mistakes):\n")
    for i, ans in enumerate(candidate_answers, 1):
        ans_str = (ans or "").strip()
        parts.append(f"---- Candidate {i} ----\n{ans_str}\n")
    parts.append(RSA_SQL_INSTRUCTIONS)

    return "\n".join(parts)


# Legacy alias for backward compatibility
aggregate_prompt = build_rsa_aggregate_prompt
