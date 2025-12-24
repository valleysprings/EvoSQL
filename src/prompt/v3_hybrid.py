"""
Hybrid Prompts for SQL Generation (V3).

Two core functions:
1. Critic Scoring: build_score_and_target_prompt - evaluate SQL and select mutation target
2. Aggregation: build_aggregated_mutation_prompt - combine candidates with same target

Parsing functions are in utils/parser/llm.py.
"""

# Import only what we need from utils.parser.llm
from utils.parser.llm import MUTATION_TARGETS

# Unified mutation instructions - covers ADD/MODIFY/REMOVE operations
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
# AGGREGATION PROMPT - Combine M candidates (each with critic analysis)
# NOTE: Use SQL_EXPERT_SYSTEM as system prompt by the caller
# ==============================================================================
SQL_HYBRID_AGGREGATION_TEMPLATE = """{question}

## {num_candidates} Candidates with Critic Analysis:

{candidates_section}

Think all the adjustments TODO. Fix the issues above. Output A SINGLE Refined SQL in ```sql``` tags.
"""


def format_exec_status(exec_info: dict, result_preview_rows: int = 10) -> str:
    """
    Format execution info for display in prompt.

    Use this function to format exec_status for build_score_and_target_prompt.

    Args:
        exec_info: Execution info dict with keys like 'syntax_valid', 'has_result',
                   'num_rows', 'result', 'error_msg', 'timeout'
        result_preview_rows: Number of result rows to show in preview (default 10)

    Returns:
        Formatted execution status string with result preview
    """
    if not exec_info:
        return "Not executed"

    if exec_info.get('timeout', False):
        return "Timeout"

    if exec_info.get('error_msg'):
        error = exec_info['error_msg']
        return f"Error: {error}"

    if exec_info.get('syntax_valid', False):
        if exec_info.get('has_result', False):
            num_rows = exec_info.get('num_rows', 0)
            result = exec_info.get('result', [])
            if result and len(result) > 0:
                preview = result[:result_preview_rows]
                status = f"OK: {num_rows} rows\nResult preview:\n{preview}"
                if isinstance(num_rows, int) and num_rows > result_preview_rows:
                    status += f"\n... ({num_rows - result_preview_rows} more rows)"
                return status
            return f"OK: {num_rows} rows"
        return "Empty result (0 rows)"

    return "Invalid SQL"


def build_aggregated_mutation_prompt(
    question: str,
    candidates: list,  # List of candidate dicts with 'sql', 'issues', 'confidence', 'reasoning', 'exec_info', 'targets'
    result_preview_rows: int = 10,
) -> str:
    """
    Build mutation prompt that combines M candidates with critic analysis.

    NOTE: The caller should use SQL_EXPERT_SYSTEM as the system prompt.
    This function builds the user/role message content only.

    Each candidate shows:
    - SQL query
    - Execution result
    - Targets: which clauses need fixing (from critic)
    - Analysis: why it's wrong (from critic's reasoning)
    - Action: what to fix (from critic's issues)

    Args:
        question: Original problem with schema.
        candidates: List of M candidate dicts (M >= 1), each with:
            - sql: SQL query string
            - targets: list of mutation targets (e.g., ['SELECT', 'AGGREGATION'])
            - reasoning: why it's wrong (Analysis)
            - issues: what to fix (Action)
            - confidence: confidence score (0-10)
            - verifier_scores: dict with syntax/schema/logic/completeness
            - exec_info: execution info dict
        result_preview_rows: Number of result preview rows

    Returns:
        Formatted user message string (no system prompt content)
    """
    num_candidates = len(candidates)

    # Build candidate section - each with its own critic analysis
    candidates_section = ""
    for i, cand in enumerate(candidates, 1):
        sql = cand.get('sql', '')
        issues = cand.get('issues', '')
        reasoning = cand.get('reasoning', '')
        exec_info = cand.get('exec_info', {})
        verifier_scores = cand.get('verifier_scores', {})
        targets = cand.get('targets', [])
        conf = cand.get('confidence', 0)

        # Format execution status with result preview
        exec_status = format_exec_status(exec_info, result_preview_rows)

        # Format scores
        scores_str = ""
        if verifier_scores:
            scores_str = f"[S:{verifier_scores.get('syntax', '?')}, Sc:{verifier_scores.get('schema', '?')}, L:{verifier_scores.get('logic', '?')}, C:{verifier_scores.get('completeness', '?')}]"

        # Build candidate section with critic analysis
        candidates_section += f"""### Candidate {i} (confidence: {conf}/10) {scores_str}
**SQL:**
```sql
{sql}
```
**Execution:** {exec_status}
"""
        # Show targets (what clauses need fixing)
        if targets:
            targets_str = ", ".join(targets)
            candidates_section += f"**What clauses need fixing:** {targets_str}\n"

        # Show analysis (why it's wrong) - from critic's reasoning
        if reasoning:
            candidates_section += f"**Analysis:** {reasoning}\n"

        # Show action (what to fix) - from critic's issues
        if issues:
            candidates_section += f"**Action:** {issues}\n"

        candidates_section += "\n"

    return SQL_HYBRID_AGGREGATION_TEMPLATE.format(
        question=question,
        num_candidates=num_candidates,
        candidates_section=candidates_section.strip(),
    )


# ==============================================================================
# CRITIC SCORING PROMPT - Score SQL and select mutation target
# NOTE: Use SQL_EXPERT_SYSTEM as system prompt by the caller
# ==============================================================================
SQL_SCORE_AND_TARGET_PROMPT = """Evaluate this SQL query.

{question}

SQL to evaluate:
```sql
{sql}
```

Execution: {exec_status}

## Scoring Rubrics (0-10 each, be strict!)

| Score | Syntax | Schema | Logic | Completeness |
|-------|--------|--------|-------|--------------|
| 10 | Perfect | Perfect match | Exactly right | Complete answer |
| 7-9 | Minor issues | Suboptimal | Mostly correct | Mostly complete |
| 4-6 | Runs w/issues | Wrong names | Partially correct | Missing parts |
| 1-3 | Syntax error | Major errors | Fundamentally wrong | Incomplete |
| 0 | Parse error | Wrong tables | Irrelevant | Doesn't answer |

Key checks:
- SYNTAX: If "Error" in execution → max 3
- SCHEMA: Text needs quotes ('val'), int doesn't (123); "Empty Result" → likely wrong filter, max 4
- LOGIC: highest→MAX/DESC, lowest→MIN/ASC, count→COUNT, aggregation needs GROUP BY
- COMPLETENESS: SELECT * vs specific columns, single value vs multiple rows

## Mutation Targets (can select multiple)
{targets_list}

## Output
```json
{{
  "reasoning": "<why the query is wrong>",
  "scores": {{"syntax": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
  "issues": "<specific fix needed>",
  "target": "<target(s), e.g. 'SELECT' or 'SELECT, AGGREGATION', or 'NONE' if all scores >= 9>"
}}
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

    NOTE: The caller should use SQL_EXPERT_SYSTEM_CRITIC as the system prompt.
    This function builds the user/role message content only.

    Args:
        question: Original problem with schema (may contain generation instructions to strip)
        sql: SQL query to evaluate
        exec_status: Execution status
        available_targets: List of mutation targets

    Returns:
        Formatted user message string (no system prompt content)
    """
    if available_targets is None:
        available_targets = MUTATION_TARGETS

    # Strip generation instructions from question (not relevant for evaluation)
    # INPUT_PROMPT_TEMPLATE ends with "Think step by step, then output SQL in ```sql``` blocks."
    clean_question = question
    for suffix in [
        "\n\nThink step by step, then output SQL in ```sql``` blocks.",
        "Think step by step, then output SQL in ```sql``` blocks.",
    ]:
        if clean_question.endswith(suffix):
            clean_question = clean_question[:-len(suffix)].rstrip()
            break

    targets_list = "\n".join([f"- {t}: {MUTATION_INSTRUCTIONS.get(t, '')}" for t in available_targets])

    return SQL_SCORE_AND_TARGET_PROMPT.format(
        question=clean_question,
        sql=sql,
        exec_status=exec_status,
        targets_list=targets_list
    )
