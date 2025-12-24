"""
V2 Execution-Based aggregation prompt.

Only contains the aggregation prompt with execution info.
Elicit prompt is in inference.py (shared by all variants).
"""

# ==============================================================================
# AGGREGATION PROMPT - Refine based on candidates with exec info
# ==============================================================================

SQL_EXEC_AGGREGATION_TASK = "Analyze these SQL candidates (with execution results) and generate an improved query."

SQL_EXEC_AGGREGATION_INSTRUCTIONS = """
Guide:
- [HAS RESULT] = likely correct, prefer these
- [EMPTY RESULT] = wrong filter/join
- [SYNTAX ERROR] = fix the mistakes
- [TIMEOUT] = inefficient query

Output your improved SQL in ```sql``` tags."""


def build_aggregation_prompt(
    question: str,
    candidates_with_exec_info: list,
    result_preview_rows: int = 10
) -> str:
    """
    Build aggregation prompt for V2 (subsequent rounds).

    Args:
        question: Original problem statement (orig_prompt)
        candidates_with_exec_info: List of dicts with exec info
        result_preview_rows: Number of result rows to show

    Returns:
        Formatted user message string
    """
    parts = [SQL_EXEC_AGGREGATION_TASK]
    parts.append(f"\n{question.strip()}\n")
    parts.append("\nCandidate SQL queries with execution results:\n")

    # Sort by execution success
    def sort_key(c):
        if c.get('has_result'):
            return (2, c.get('num_rows', 0))
        elif c.get('timeout'):
            return (1, 0)
        return (0, 0)

    sorted_candidates = sorted(candidates_with_exec_info, key=sort_key, reverse=True)

    for i, cand in enumerate(sorted_candidates, 1):
        sql_str = (cand.get('sql') or "").strip()

        if cand.get('timeout'):
            status = "[TIMEOUT]"
            result_preview = ""
        elif not cand.get('syntax_valid'):
            error = cand.get('error_msg', 'unknown error')
            status = f"[SYNTAX ERROR: {error}]"
            result_preview = ""
        elif cand.get('has_result'):
            num_rows = cand.get('num_rows', '?')
            result = cand.get('result', [])
            status = f"[HAS RESULT: {num_rows} rows]"
            if result:
                preview_rows = result[:result_preview_rows]
                result_preview = f"\nResult preview:\n{preview_rows}"
                if isinstance(num_rows, int) and num_rows > result_preview_rows:
                    result_preview += f"\n... ({num_rows - result_preview_rows} more rows)"
            else:
                result_preview = ""
        else:
            status = "[EMPTY RESULT]"
            result_preview = ""

        parts.append(f"---- Candidate {i} {status} ----\n{sql_str}{result_preview}\n")

    parts.append(SQL_EXEC_AGGREGATION_INSTRUCTIONS)

    return "\n".join(parts)
