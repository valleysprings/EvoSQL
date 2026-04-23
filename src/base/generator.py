"""
Generator Operator - SQL generation for candidates and experience.

Two responsibilities:
1. Generate candidates: elicit (Round 0) + aggregation (Round 1+)
2. Generate experience: auxiliary SQLs for verification

All prompt building logic is integrated here - no external wrappers.
"""

from typing import List, Dict, Callable

from utils.parser.llm import (
    parse_auxiliary_sql_response,
)
from prompt.generator import (
    AGGREGATED_MUTATION_TEMPLATE,
    AGGREGATED_MUTATION_ADAPTIVE_TEMPLATE,
    NONE_EXEC_TASK,
    NONE_EXEC_INSTRUCTIONS,
    EXEC_TASK,
    EXEC_INSTRUCTIONS,
    AUXILIARY_SQL_TEMPLATE,
    AUX_TYPE_DESCRIPTIONS,
)


# =============================================================================
# Prompt Building Functions - Lineage
# =============================================================================

MAX_RESULT_PREVIEW_CHARS = 2000

def format_exec_status(exec_info: dict, result_preview_rows: int = 10) -> str:
    """
    Format execution info for display in prompt.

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
                preview_str = str(preview)
                if len(preview_str) > MAX_RESULT_PREVIEW_CHARS:
                    preview_str = preview_str[:MAX_RESULT_PREVIEW_CHARS] + "... (truncated)"
                status = f"OK: {num_rows} rows\nResult preview:\n{preview_str}"
                if isinstance(num_rows, int) and num_rows > result_preview_rows:
                    status += f"\n... ({num_rows - result_preview_rows} more rows)"
                return status
            return f"OK: {num_rows} rows"
        return "Empty result (0 rows)"

    return "Invalid SQL"


def build_aggregated_mutation_prompt(
    question: str,
    candidates: list,
    result_preview_rows: int = 10,
) -> str:
    """
    Build mutation prompt that combines M candidates with critic diagnosis.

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
        sql = cand.sql
        issues = cand.issues or ''
        reasoning = cand.reasoning or ''
        exec_info = cand.exec_info
        verifier_scores = cand.verifier_scores or {}
        targets = cand.targets if hasattr(cand, 'targets') else []
        conf = cand.confidence

        # Format execution status with result preview
        exec_status = format_exec_status(exec_info, result_preview_rows)

        # Format scores
        scores_str = ""
        if verifier_scores:
            scores_str = f"[A:{verifier_scores.get('alignment', '?')}, Sc:{verifier_scores.get('schema', '?')}, L:{verifier_scores.get('logic', '?')}, C:{verifier_scores.get('completeness', '?')}]"

        discrepancy_summary = getattr(cand, 'discrepancy_summary', '') or ''
        root_causes = getattr(cand, 'root_causes', []) or []

        candidates_section += f"""### Candidate {i} (confidence: {conf}/10) {scores_str}
**SQL:**
```sql
{sql}
```
**Execution:** {exec_status}
"""
        if targets:
            targets_str = ", ".join(targets)
            candidates_section += f"**Suggested focus:** {targets_str}\n"

        if discrepancy_summary:
            candidates_section += f"**Discrepancy:** {discrepancy_summary}\n"

        if root_causes:
            causes_str = "; ".join(
                f"{rc.get('clause', 'GENERAL')}: {rc.get('cause', '')}"
                for rc in root_causes if rc.get('cause')
            )
            if causes_str:
                candidates_section += f"**Root causes:** {causes_str}\n"

        if reasoning:
            candidates_section += f"**Diagnosis:** {reasoning}\n"

        if issues:
            candidates_section += f"**Repair direction:** {issues}\n"

        candidates_section += "\n"

    return AGGREGATED_MUTATION_TEMPLATE.format(
        question=question,
        num_candidates=num_candidates,
        candidates_section=candidates_section.strip(),
    )


# =============================================================================
# Prompt Building Functions - Adaptive
# =============================================================================

def build_aggregated_mutation_adaptive_prompt(
    question: str,
    candidates: list,
    experience: list = None,
    result_preview_rows: int = 5,
) -> str:
    """Build mutation prompt with candidates + accumulated experience."""
    # Build experience section
    experience_section = ""
    if experience:
        # Sort by score if available
        sorted_exp = sorted(
            experience,
            key=lambda e: (e.get('score', 0), -e.get('created_iter', 0)),
            reverse=True
        )

        for i, exp in enumerate(sorted_exp, 1):
            purpose = exp.get('purpose', 'check')
            desc = exp.get('description', '')
            result = exp.get('result', 'N/A')
            score = exp.get('score')
            error = exp.get('error')

            # Format result compactly
            if error:
                result_str = "Error"
            elif isinstance(result, list):
                if len(result) == 0:
                    result_str = "Empty (0 rows)"
                elif len(result) == 1 and len(result[0]) == 1:
                    result_str = str(result[0][0])
                elif len(result) <= 3:
                    result_str = str(result)
                else:
                    result_str = f"{result[:result_preview_rows]}... ({len(result)} rows)"
            else:
                result_str = str(result)

            score_str = f" (score: {score})" if score is not None else ""
            experience_section += f"- [{purpose}]{score_str} {desc}: {result_str}\n"
    else:
        experience_section = "No auxiliary SQL results available.\n"

    # Build candidates section with the same detail level as co-evolve diagnosis
    candidates_section = ""
    for i, cand in enumerate(candidates, 1):
        sql = cand.sql
        conf = cand.confidence
        issues = cand.issues or ''
        reasoning = cand.reasoning or ''
        discrepancy_summary = getattr(cand, 'discrepancy_summary', '') or ''
        root_causes = getattr(cand, 'root_causes', []) or []
        exec_info = cand.exec_info
        verifier_scores = cand.verifier_scores or {}
        targets = cand.targets if hasattr(cand, 'targets') else []
        exec_status = format_exec_status(exec_info, result_preview_rows)

        # Format scores
        scores_str = ""
        if verifier_scores:
            scores_str = f"[A:{verifier_scores.get('alignment', '?')}, Sc:{verifier_scores.get('schema', '?')}, L:{verifier_scores.get('logic', '?')}, C:{verifier_scores.get('completeness', '?')}]"

        candidates_section += f"""### Candidate {i} (confidence: {conf}/10) {scores_str}
**SQL:**
```sql
{sql}
```
        **Execution:** {exec_status}
"""
        if targets:
            targets_str = ", ".join(targets)
            candidates_section += f"**Suggested focus:** {targets_str}\n"

        if discrepancy_summary:
            candidates_section += f"**Discrepancy:** {discrepancy_summary}\n"

        if root_causes:
            causes_str = "; ".join(
                f"{rc.get('clause', 'GENERAL')}: {rc.get('cause', '')}"
                for rc in root_causes if rc.get('cause')
            )
            if causes_str:
                candidates_section += f"**Root causes:** {causes_str}\n"

        if reasoning:
            candidates_section += f"**Diagnosis:** {reasoning}\n"

        if issues:
            candidates_section += f"**Repair direction:** {issues}\n"

        candidates_section += "\n"

    return AGGREGATED_MUTATION_ADAPTIVE_TEMPLATE.format(
        question=question,
        experience_section=experience_section,
        num_candidates=len(candidates),
        candidates_section=candidates_section.strip(),
    )


# =============================================================================
# Prompt Building Functions - Iteration
# =============================================================================

def build_none_exec_aggregate_prompt(
    question: str,
    candidate_answers: List[str],
) -> str:
    """
    Build aggregation prompt without execution info.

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


def build_exec_aggregate_prompt(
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
        exec_info = c.exec_info
        if exec_info.get('has_result'):
            return (2, exec_info.get('num_rows', 0))
        elif exec_info.get('timeout'):
            return (1, 0)
        return (0, 0)

    sorted_candidates = sorted(candidates_with_exec_info, key=sort_key, reverse=True)

    for i, cand in enumerate(sorted_candidates, 1):
        exec_info = cand.exec_info
        sql_str = cand.sql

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
                preview_str = str(preview_rows)
                if len(preview_str) > MAX_RESULT_PREVIEW_CHARS:
                    preview_str = preview_str[:MAX_RESULT_PREVIEW_CHARS] + "... (truncated)"
                result_preview = f"\nResult preview:\n{preview_str}"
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


# =============================================================================
# Prompt Building Functions - Auxiliary SQL
# =============================================================================

def build_auxiliary_sql_prompt(
    schema: str,
    question: str,
    aux_type: str,
    suggestions: list,
    num_auxiliary: int = 3,
) -> str:
    """Build prompt for generating auxiliary SQLs."""
    aux_type_desc = AUX_TYPE_DESCRIPTIONS.get(aux_type, 'General verification')
    suggestions_str = "\n".join(f"- {s}" for s in suggestions) if suggestions else "- General verification needed"

    return AUXILIARY_SQL_TEMPLATE.format(
        schema=schema,
        question=question,
        aux_type=aux_type,
        aux_type_description=aux_type_desc,
        suggestions=suggestions_str,
        num_auxiliary=num_auxiliary,
    )


# =============================================================================
# Main Generator Operators
# =============================================================================

def build_elicit_prompt(
    problem,
    build_elicit_fn: Callable,
    render_prompt_fn: Callable,
) -> str:
    """
    Build elicit prompt for initial generation (Round 0).

    Args:
        problem: Problem dataclass with 'prompt'
        build_elicit_fn: Function to build raw elicit prompt
        render_prompt_fn: Function to render with chat template

    Returns:
        Formatted prompt string
    """
    question = problem.prompt
    prompt = build_elicit_fn(question)
    return render_prompt_fn(prompt, phase="elicit")


def build_aggregated_prompt(
    problem,
    candidates: List[Dict],
    render_prompt_fn: Callable,
    method: str = "co-evolve",
    experience: list = None,
) -> str:
    """
    Build aggregated mutation prompt (Round 1+).

    Each candidate has its own targets, analysis, and action from critic.

    Args:
        problem: Problem dataclass with 'prompt'
        candidates: List of candidates with targets/reasoning/issues
        render_prompt_fn: Function to render with chat template
        method: Method type ("co-evolve", "adaptive", "self-evolve_exec", "self-evolve_no_exec")
        experience: Experience list (for adaptive method)

    Returns:
        Formatted prompt string
    """
    question = problem.prompt

    if method == "adaptive":
        prompt = build_aggregated_mutation_adaptive_prompt(
            question=question,
            candidates=candidates,
            experience=experience or []
        )
    elif method == "self-evolve_exec":
        prompt = build_exec_aggregate_prompt(
            question=question,
            candidates_with_exec_info=candidates
        )
    elif method == "self-evolve_no_exec":
        candidate_sqls = [c.sql for c in candidates]
        prompt = build_none_exec_aggregate_prompt(
            question=question,
            candidate_answers=candidate_sqls
        )
    else:  # co-evolve
        prompt = build_aggregated_mutation_prompt(
            question=question,
            candidates=candidates
        )

    return render_prompt_fn(prompt, phase="aggregate")


# =============================================================================
# Auxiliary SQL Generation (Experience)
# =============================================================================

def generate_auxiliary_sqls(
    problem,
    n_aux: int,
    aux_type: str,
    suggestions: List[str],
    # Prompt rendering
    render_prompt_fn: Callable,
    # vLLM
    llm,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    # Logging
    logger=None,
) -> List[Dict]:
    """
    Generate auxiliary SQLs via LLM (no execution).

    Execution should be handled by the caller using execute_to_pool.

    Args:
        problem: Problem dict
        n_aux: Number of auxiliary SQLs to generate
        aux_type: Type of auxiliary SQL
        suggestions: What to check
        render_prompt_fn: Function to render prompt
        llm: vLLM model
        temperature: Sampling temperature
        max_tokens: Max tokens
        logger: Optional logger

    Returns:
        List of auxiliary SQL dicts with 'sql', 'purpose', 'description'
    """
    schema = problem.schema
    question = problem.question

    if not suggestions:
        suggestions = ['General verification needed']

    prompt = build_auxiliary_sql_prompt(schema, question, aux_type, suggestions, n_aux)
    rendered = render_prompt_fn(prompt)

    from base.llm_exec import execute_with_generation_config
    outputs = execute_with_generation_config(
        llm, [rendered], n=1, temperature=temperature, max_tokens=max_tokens
    )

    response = outputs[0].outputs[0].text
    aux_sqls = parse_auxiliary_sql_response(response)

    return aux_sqls if aux_sqls else []
