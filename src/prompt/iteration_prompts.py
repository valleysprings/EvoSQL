"""
Iteration-Evolve Prompts for SQL Generation.

Two aggregation styles:
1. none_exec_aggregate - simple list of candidates (no execution info)
2. exec_aggregate - candidates with execution results

Both are Markovian (use only previous round candidates).
"""

from typing import List


# ==============================================================================
# NON-EXEC AGGREGATION PROMPT - Aggregate multiple candidates (simple)
# ==============================================================================

NONE_EXEC_TASK = '''Analyze these candidate SQL queries and generate a correct, improved version.'''

NONE_EXEC_INSTRUCTIONS = """
Compare the candidates:
- Identify which approaches are correct vs incorrect
- Combine the best ideas from multiple candidates
- Fix any errors found

Output your improved SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```"""


def none_exec_aggregate(
    question: str,
    candidate_answers: List[str],
) -> str:
    """
    Build aggregation prompt without execution info.

    NOTE: The caller should use SQL_EXPERT_SYSTEM as the system prompt.

    Args:
        question: Original problem statement (with database schema for SQL).
        candidate_answers: List of candidate SQL strings

    Returns:
        Formatted user message string
    """
    parts = []
    parts.append(NONE_EXEC_TASK)
    parts.append("\n" + question.strip() + "\n")
    parts.append("\nCandidate SQL queries (may contain mistakes):\n")
    for i, ans in enumerate(candidate_answers, 1):
        ans_str = (ans or "").strip()
        parts.append(f"---- Candidate {i} ----\n{ans_str}\n")
    parts.append(NONE_EXEC_INSTRUCTIONS)

    return "\n".join(parts)


# ==============================================================================
# EXEC-BASED AGGREGATION PROMPT - With execution info
# ==============================================================================

EXEC_TASK = "Analyze these SQL candidates (with execution results) and generate an improved query."

EXEC_INSTRUCTIONS = """
Guide:
- [HAS RESULT] = likely correct, prefer these
- [EMPTY RESULT] = wrong filter/join
- [SYNTAX ERROR] = fix the mistakes
- [TIMEOUT] = inefficient query

Output your improved SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```"""


def exec_aggregate(
    question: str,
    candidates_with_exec_info: list,
    result_preview_rows: int = 10
) -> str:
    """
    Build aggregation prompt with execution info.

    Args:
        question: Original problem statement (orig_prompt)
        candidates_with_exec_info: List of dicts with exec info
        result_preview_rows: Number of result rows to show

    Returns:
        Formatted user message string
    """
    parts = [EXEC_TASK]
    parts.append(f"\n{question.strip()}\n")
    parts.append("\nCandidate SQL queries with execution results:\n")

    # Sort by execution success
    def sort_key(c):
        exec_info = c.get('exec_info', c)  # Support both nested and flat structure
        if exec_info.get('has_result'):
            return (2, exec_info.get('num_rows', 0))
        elif exec_info.get('timeout'):
            return (1, 0)
        return (0, 0)

    sorted_candidates = sorted(candidates_with_exec_info, key=sort_key, reverse=True)

    for i, cand in enumerate(sorted_candidates, 1):
        # Support both nested and flat structure
        if 'exec_info' in cand:
            exec_info = cand['exec_info']
            sql_str = cand.get('sql', '')
        else:
            exec_info = cand
            sql_str = cand.get('sql', '')

        sql_str = (sql_str or "").strip()

        if exec_info.get('timeout'):
            status = "[TIMEOUT]"
            result_preview = ""
        elif not exec_info.get('syntax_valid'):
            error = exec_info.get('error_msg', 'unknown error')
            status = f"[SYNTAX ERROR: {error}]"
            result_preview = ""
        elif exec_info.get('has_result'):
            num_rows = exec_info.get('num_rows', '?')
            result = exec_info.get('result', [])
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

    parts.append(EXEC_INSTRUCTIONS)

    return "\n".join(parts)
