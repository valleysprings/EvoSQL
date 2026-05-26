"""
Generator Operator - SQL generation for candidates and experience.

Two responsibilities:
1. Generate candidates: elicit (Round 0) + aggregation (Round 1+)
2. Generate experience: auxiliary SQLs for verification

All prompt building logic is integrated here - no external wrappers.
"""

from typing import List, Dict, Callable, Optional

from utils.parser.llm import (
    parse_auxiliary_sql_response,
)
from prompt.generator import (
    build_elicit_prompt as build_raw_elicit_prompt,
    build_aggregated_mutation_prompt as build_raw_aggregated_mutation_prompt,
    # build_aggregated_mutation_adaptive_prompt as build_raw_aggregated_mutation_adaptive_prompt,
    build_none_exec_aggregate_prompt as build_raw_none_exec_aggregate_prompt,
    build_exec_aggregate_prompt as build_raw_exec_aggregate_prompt,
    build_cluster_aggregation_prompt as build_raw_cluster_aggregation_prompt,
)


# =============================================================================
# Prompt Building Functions - Lineage
# =============================================================================

MAX_RESULT_PREVIEW_CHARS = 2000


def get_cluster_sql_variants(cand, max_variants: Optional[int] = None) -> List[str]:
    """Return de-duplicated SQL variants attached to a cluster representative."""
    raw_sqls = getattr(cand, 'cluster_sqls', None) or [getattr(cand, 'sql', '')]
    seen = set()
    sqls = []
    for sql in raw_sqls:
        sql = (sql or '').strip()
        if not sql or sql in seen:
            continue
        seen.add(sql)
        sqls.append(sql)
        if max_variants is not None and max_variants > 0 and len(sqls) >= max_variants:
            break
    return sqls


def format_sql_variants(sqls: List[str], max_variants: Optional[int] = None) -> str:
    """Format one or more SQL variants for a prompt card."""
    if max_variants is not None and max_variants > 0:
        sqls = sqls[:max_variants]
    if len(sqls) <= 1:
        sql = sqls[0] if sqls else ""
        return f"""**SQL:**
```sql
{sql}
```"""

    parts = ["**SQL variants in this cluster (deduplicated):**"]
    for idx, sql in enumerate(sqls, 1):
        parts.append(f"""Variant {idx}:
```sql
{sql}
```""")
    return "\n".join(parts)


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


def format_candidate_score_status(cand) -> str:
    parts = []
    reward_score = getattr(cand, 'reward_score', None)
    pairwise_utility = getattr(cand, 'pairwise_utility', None)
    utility = getattr(cand, 'utility', None)
    confidence = getattr(cand, 'confidence', None)

    if reward_score is not None:
        parts.append(f"reward_score={reward_score:.4f}")
    if pairwise_utility is not None:
        parts.append(f"pairwise_utility={pairwise_utility:.4f}")
    if utility is not None:
        parts.append(f"utility={utility:.4f}")
    elif confidence is not None and confidence >= 0:
        parts.append(f"confidence={confidence:.2f}")

    return ", ".join(parts)


def build_cluster_aggregation_prompt(
    schema: str,
    question: str,
    hint: str,
    cluster_reps: list,
    cluster_sizes: list,
    render_prompt_fn: Callable,
    best_cluster: int = 1,
    cumulative_summary: str = "",
    result_preview_rows: int = 10,
    max_sql_variants: Optional[int] = None,
) -> str:
    clusters_section = ""
    for i, (rep, size) in enumerate(zip(cluster_reps, cluster_sizes), 1):
        exec_status = format_exec_status(rep.exec_info, result_preview_rows)
        sql_block = format_sql_variants(
            get_cluster_sql_variants(rep, max_variants=max_sql_variants),
            max_variants=max_sql_variants,
        )
        score_status = format_candidate_score_status(rep)
        score_line = f"**Score:** {score_status}\n" if score_status else ""
        issue_line = f"**Issue:** {rep.issues}\n" if getattr(rep, 'issues', None) else ""
        clusters_section += f"""### Cluster {i} (size={size})
{sql_block}
**Execution:** {exec_status}
{score_line}
{issue_line}

"""
    prompt = build_raw_cluster_aggregation_prompt(
        schema=schema,
        question=question,
        hint=hint,
        clusters_section=clusters_section.strip(),
        num_clusters=len(cluster_reps),
        best_cluster=best_cluster,
        cumulative_summary=cumulative_summary,
    )
    return render_prompt_fn(prompt, phase="aggregate")


def build_aggregated_mutation_prompt(
    schema: str,
    question: str,
    hint: str,
    candidates: list,
    result_preview_rows: int = 10,
    cumulative_summary: str = "",
) -> str:
    """
    Build mutation prompt that combines M candidates with critic diagnosis.

    Args:
        question: Original problem with schema.
        candidates: List of M candidate dicts (M >= 1), each with:
            - sql: SQL query string
            - issues: what to fix (Action)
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
        exec_info = cand.exec_info

        # Format execution status with result preview
        exec_status = format_exec_status(exec_info, result_preview_rows)

        candidates_section += f"""### Candidate {i}
**SQL:**
```sql
{sql}
```
**Execution:** {exec_status}
"""
        score_status = format_candidate_score_status(cand)
        if score_status:
            candidates_section += f"**Score:** {score_status}\n"
        if issues:
            candidates_section += f"**Issue:** {issues}\n"

        candidates_section += "\n"

    summary_section = f"## Cumulative Summary\n{cumulative_summary}" if cumulative_summary else ""

    return build_raw_aggregated_mutation_prompt(
        schema=schema,
        question=question,
        hint=hint,
        num_candidates=num_candidates,
        candidates_section=candidates_section.strip(),
        summary_section=summary_section,
    )


# =============================================================================
# Prompt Building Functions - Adaptive
# =============================================================================

def build_aggregated_mutation_adaptive_prompt(
    schema: str,
    question: str,
    hint: str,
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
        issues = cand.issues or ''
        exec_info = cand.exec_info
        exec_status = format_exec_status(exec_info, result_preview_rows)

        candidates_section += f"""### Candidate {i}
**SQL:**
```sql
{sql}
```
**Execution:** {exec_status}
"""
        if issues:
            candidates_section += f"**Issue:** {issues}\n"

        candidates_section += "\n"

    # Adaptive template is disabled; fall back to co-evolve mutation prompt
    return build_raw_aggregated_mutation_prompt(
        schema=schema,
        question=question,
        hint=hint,
        num_candidates=len(candidates),
        candidates_section=candidates_section.strip(),
        summary_section="",
    )


# =============================================================================
# Prompt Building Functions - Iteration
# =============================================================================

def build_none_exec_aggregate_prompt(
    question: str,
    candidate_answers: List[str],
    schema: str = "",
    hint: str = "",
) -> str:
    """
    Build aggregation prompt without execution info.

    Args:
        question: Original question text.
        candidate_answers: List of candidate SQL strings
        schema: Database schema.
        hint: Question-specific hint.

    Returns:
        Formatted user message string
    """
    parts = []
    for i, ans in enumerate(candidate_answers, 1):
        ans_str = (ans or "").strip()
        parts.append(f"""### Candidate {i}
**SQL:**
```sql
{ans_str}
```

""")
    return build_raw_none_exec_aggregate_prompt(
        schema=schema,
        question=question,
        hint=hint,
        candidate_blocks="".join(parts).rstrip(),
        num_candidates=len(candidate_answers),
    )


def build_exec_aggregate_prompt(
    question: str,
    candidates_with_exec_info: list,
    result_preview_rows: int = 10,
    use_cluster_mode: bool = False,
    schema: str = "",
    hint: str = "",
) -> str:
    """
    Build aggregation prompt with execution info.

    Args:
        question: Original question text.
        candidates_with_exec_info: List of dicts with exec info
        result_preview_rows: Number of result rows to show
        use_cluster_mode: Whether candidates represent cluster representatives
        schema: Database schema.
        hint: Question-specific hint.

    Returns:
        Formatted user message string
    """
    parts = []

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
            status = "Timeout"
            result_preview = ""
        elif not exec_info.get('syntax_valid'):
            error = exec_info.get('error_msg', 'unknown error')
            status = f"Syntax error: {error}"
            result_preview = ""
        elif exec_info.get('has_result'):
            num_rows = exec_info.get('num_rows', '?')
            result = exec_info.get('result', [])
            status = f"OK: {num_rows} rows"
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
            status = "Empty result (0 rows)"
            result_preview = ""

        card_label = "Cluster" if use_cluster_mode else "Candidate"
        sql_block = (
            format_sql_variants(get_cluster_sql_variants(cand))
            if use_cluster_mode
            else f"""**SQL:**
```sql
{sql_str}
```"""
        )

        parts.append(f"""### {card_label} {i}
{sql_block}
**Execution:** {status}{result_preview}

""")

    return build_raw_exec_aggregate_prompt(
        schema=schema,
        question=question,
        hint=hint,
        candidate_blocks="".join(parts).rstrip(),
        use_cluster_mode=use_cluster_mode,
        num_candidates=len(sorted_candidates),
    )


# =============================================================================
# Prompt Building Functions - Auxiliary SQL
# =============================================================================

def build_auxiliary_sql_prompt(
    schema: str,
    question: str,
    hint: str,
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
        hint=hint,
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
    render_prompt_fn: Callable,
) -> str:
    """
    Build elicit prompt for initial generation (Round 0).

    Args:
        problem: Problem dataclass with 'schema', 'question', 'hint'
        render_prompt_fn: Function to render with chat template

    Returns:
        Formatted prompt string
    """
    schema = problem.schema
    question = problem.question
    hint = problem.hint
    prompt = build_raw_elicit_prompt(schema, question, hint)
    return render_prompt_fn(prompt, phase="elicit")


def build_aggregated_prompt(
    problem,
    candidates: List[Dict],
    render_prompt_fn: Callable,
    method: str = "co-evolve",
    experience: list = None,
) -> str:
    """
    Build aggregated prompt (Round 1+).

    Args:
        problem: Problem dataclass with 'schema', 'question', 'hint'
        candidates: List of candidates with execution info and critic issues
        render_prompt_fn: Function to render with chat template
        method: Method type ("co-evolve", "adaptive", "self-evolve_exec", "self-evolve_no_exec")
        experience: Experience list (for adaptive method)

    Returns:
        Formatted prompt string
    """
    schema = problem.schema
    question = problem.question
    hint = problem.hint

    if method == "adaptive":
        prompt = build_aggregated_mutation_adaptive_prompt(
            schema=schema,
            question=question,
            hint=hint,
            candidates=candidates,
            experience=experience or []
        )
    elif method == "self-evolve_exec":
        prompt = build_exec_aggregate_prompt(
            schema=schema,
            question=question,
            hint=hint,
            candidates_with_exec_info=candidates,
            use_cluster_mode=getattr(problem, 'use_cluster_mode', False)
        )
    elif method == "self-evolve_no_exec":
        candidate_sqls = [c.sql for c in candidates]
        prompt = build_none_exec_aggregate_prompt(
            schema=schema,
            question=question,
            hint=hint,
            candidate_answers=candidate_sqls
        )
    else:  # co-evolve
        prompt = build_aggregated_mutation_prompt(
            schema=schema,
            question=question,
            hint=hint,
            candidates=candidates,
            cumulative_summary=getattr(problem, 'cumulative_summary', '') or '',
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
    hint = getattr(problem, 'hint', '') or ''

    if not suggestions:
        suggestions = ['General verification needed']

    prompt = build_auxiliary_sql_prompt(schema, question, hint, aux_type, suggestions, n_aux)
    rendered = render_prompt_fn(prompt)

    from base.llm_exec import execute_with_generation_config
    outputs = execute_with_generation_config(
        llm, [rendered], n=1, temperature=temperature, max_tokens=max_tokens
    )

    if not outputs or not getattr(outputs[0], 'outputs', None):
        return []

    response = outputs[0].outputs[0].text
    aux_sqls = parse_auxiliary_sql_response(response)

    return aux_sqls if aux_sqls else []
