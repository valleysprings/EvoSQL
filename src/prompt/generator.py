"""
Generator Prompt Templates and Constants.

Contains only raw templates and constants - no logic.
Prompt building functions are in base/generator.py.
"""

# ==============================================================================
# ELICIT PROMPT
# ==============================================================================

GENERATION_INSTRUCTIONS = '''Think step by step, then output your final SQL in ```sql``` blocks like this:

Before writing the final SQL, check:
- Treat `Question` and `Hint` as separate fields. The hint is unique to this question and should be used only as question-specific evidence.
- For highest/lowest/top/bottom/oldest/newest questions, use MAX/MIN or ORDER BY ... LIMIT 1 unless the question explicitly asks for all tied rows. Plural nouns alone, such as "which districts have the highest", usually still mean top-1.
- Return only the requested columns, in the requested order.
- Percent/rate values may be stored as decimal fractions such as 0.3 or 0.9049. Do not multiply by 100 unless asked.
- If the question defines a rate as numerator / denominator, prefer computing that ratio directly; otherwise a matching `Percent (%) ...` column can be used as the decimal rate.
- Prefer stable ID joins over name joins when schema keys are available.

```sql
SELECT column FROM table WHERE condition;
```'''


def build_elicit_prompt(schema: str, question: str, hint: str) -> str:
    """Build the user prompt for initial SQL generation."""
    return f"""Schema:
{schema}

Question: {question}
Hint: {hint}

{GENERATION_INSTRUCTIONS}"""


# ==============================================================================
# AGGREGATION PROMPT TEMPLATES
# ==============================================================================

# Co-evolve: aggregated mutation with critic diagnosis
AGGREGATED_MUTATION_TEMPLATE = """Schema:
{schema}

Question: {question}
Hint: {hint}

{summary_section}

## {num_candidates} Candidate Cards
Each card contains the current SQL, its execution summary, and the critic issue summary.

{candidates_section}

Synthesize the strongest ideas across the cards. Fix the diagnosed issues and output exactly ONE refined SQL in ```sql``` tags:

Checklist for the refined SQL:
- Treat `Question` and `Hint` as separate fields. Use the hint only as evidence for this exact question.
- Highest/lowest/top/bottom/oldest/newest usually needs MAX/MIN or ORDER BY ... LIMIT 1; use a MAX/MIN subquery only when all tied rows are explicitly requested.
- Keep the exact requested output columns and order.
- Percent/rate columns can be decimal fractions. Compute explicit numerator / denominator formulas directly when the question provides them.

```sql
SELECT column FROM table WHERE condition;
```
"""


def build_aggregated_mutation_prompt(
    schema: str,
    question: str,
    hint: str,
    num_candidates: int,
    candidates_section: str,
    summary_section: str = "",
) -> str:
    """Build the co-evolve aggregation user prompt."""
    return AGGREGATED_MUTATION_TEMPLATE.format(
        schema=schema,
        question=question,
        hint=hint,
        num_candidates=num_candidates,
        candidates_section=candidates_section,
        summary_section=summary_section.strip(),
    )

# Adaptive: aggregated mutation with experience
# AGGREGATED_MUTATION_ADAPTIVE_TEMPLATE = """{question}

# ## Accumulated Experience (Auxiliary SQL Results)
# {experience_section}

# ## {num_candidates} Candidate Cards
# {candidates_section}

# Use the experience plus each candidate's execution summary and critic issue summary to produce exactly ONE improved SQL in ```sql``` tags:

# Checklist:
# - Treat `Question` and `Hint` as separate fields. Use the hint only as evidence for this exact question.
# - Highest/lowest/top/bottom/oldest/newest usually needs MAX/MIN or ORDER BY ... LIMIT 1; use a MAX/MIN subquery only when all tied rows are explicitly requested.
# - Keep the exact requested output columns and order.
# - Percent/rate columns can be decimal fractions. Compute explicit numerator / denominator formulas directly when the question provides them.

# ```sql
# SELECT column FROM table WHERE condition;
# ```
# """


# def build_aggregated_mutation_adaptive_prompt(
#     question: str,
#     experience_section: str,
#     num_candidates: int,
#     candidates_section: str,
# ) -> str:
#     """Build the adaptive aggregation user prompt."""
#     return AGGREGATED_MUTATION_ADAPTIVE_TEMPLATE.format(
#         question=question,
#         experience_section=experience_section,
#         num_candidates=num_candidates,
#         candidates_section=candidates_section,
#     )

# ==============================================================================
# CLUSTER AGGREGATION PROMPT
# ==============================================================================

CLUSTER_AGGREGATION_TEMPLATE = """Schema:
{schema}

Question: {question}
Hint: {hint}

## {num_clusters} Execution-Equivalent Clusters
Each cluster groups SQLs that return the same result. Cluster size = number of candidates that agreed on this result.

{clusters_section}

## Most Confident Cluster
Cluster {best_cluster} is currently the most likely correct answer based on prior elimination analysis.

{cumulative_summary_section}

## Task
Continue the elimination analysis. For each cluster, check for fatal semantic errors (wrong columns, wrong row count, wrong filter, empty result). Then generate ONE improved SQL that fixes any remaining issues in the most confident cluster, or adopts a better cluster if the analysis reveals it.

Checklist:
- Treat `Question` and `Hint` as separate fields. Use the hint only as evidence for this exact question.
- Highest/lowest/top/bottom/oldest/newest usually needs MAX/MIN or ORDER BY ... LIMIT 1.
- Keep the exact requested output columns and order.
- Percent/rate columns can be decimal fractions.

```sql
SELECT column FROM table WHERE condition;
```
"""


def build_cluster_aggregation_prompt(
    schema: str,
    question: str,
    hint: str,
    clusters_section: str,
    num_clusters: int,
    best_cluster: int = 1,
    cumulative_summary: str = "",
) -> str:
    summary_section = f"## Prior Analysis\n{cumulative_summary}" if cumulative_summary else ""
    return CLUSTER_AGGREGATION_TEMPLATE.format(
        schema=schema,
        question=question,
        hint=hint,
        num_clusters=num_clusters,
        clusters_section=clusters_section,
        best_cluster=best_cluster,
        cumulative_summary_section=summary_section,
    )


# ==============================================================================
# SELF-EVOLVE PROMPTS
# ==============================================================================

# Non-exec aggregation
NONE_EXEC_TASK = '''Compare these candidate SQL queries and generate the best improved version.'''

NONE_EXEC_INSTRUCTIONS = """
Guide:
- Use only the question, schema, and candidate SQLs
- If a `Hint` section is present, use it as evidence for this exact question only
- Compare approaches and identify likely semantic mistakes
- Combine the best ideas from multiple candidates
- Output one corrected SQL

Output your improved SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```"""

# Exec-based aggregation
EXEC_TASK = "Compare these SQL candidates with execution evidence and generate one improved query."

EXEC_INSTRUCTIONS = """
Guide:
- Prefer candidates whose execution evidence matches the question better
- If a `Hint` section is present, use it as evidence for this exact question only
- [HAS RESULT] suggests the query is executable, but semantics may still be wrong
- [EMPTY RESULT] often indicates a wrong filter or join path
- [SYNTAX ERROR] means the structure must be repaired
- [TIMEOUT] suggests an inefficient or pathological query

Output your improved SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```"""

EXEC_INSTRUCTIONS_CLUSTER = """
Guide:
- These candidates represent diverse execution results (one per cluster)
- Prefer candidates whose execution evidence matches the question better
- If a `Hint` section is present, use it as evidence for this exact question only
- [HAS RESULT] suggests the query is executable, but semantics may still be wrong
- [EMPTY RESULT] often indicates a wrong filter or join path
- [SYNTAX ERROR] means the structure must be repaired
- [TIMEOUT] suggests an inefficient or pathological query

Output your improved SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```"""


def build_none_exec_aggregate_prompt(question: str, candidate_blocks: str) -> str:
    """Build the non-exec self-evolve aggregation user prompt."""
    return "\n".join(
        [
            NONE_EXEC_TASK,
            "\n" + question.strip() + "\n",
            "\nCandidate SQL queries (may contain mistakes):\n",
            candidate_blocks,
            NONE_EXEC_INSTRUCTIONS,
        ]
    )


def build_exec_aggregate_prompt(question: str, candidate_blocks: str, use_cluster_mode: bool = False) -> str:
    """Build the exec-based self-evolve aggregation user prompt."""
    instructions = EXEC_INSTRUCTIONS_CLUSTER if use_cluster_mode else EXEC_INSTRUCTIONS
    return "\n".join(
        [
            EXEC_TASK,
            f"\n{question.strip()}\n",
            "\nCandidate SQL queries with execution results:\n",
            candidate_blocks,
            instructions,
        ]
    )

# ==============================================================================
# AUXILIARY SQL GENERATION TEMPLATE
# ==============================================================================

# AUXILIARY_SQL_TEMPLATE = """You are a SQL expert. Generate auxiliary SQLs for verification.

# ## Database Schema
# {schema}

# ## Question
# {question}

# ## Hint
# {hint}

# ## Auxiliary Type: {aux_type}
# {aux_type_description}

# ## What to Check
# {suggestions}

# ## Task
# Generate {num_auxiliary} simple auxiliary SQLs. Each should:
# - Be simple (prefer single table)
# - Check ONE specific thing
# - Help answer the main question

# ## Output Format
# ```json
# {{
#   "auxiliary_sqls": [
#     {{"purpose": "{aux_type}", "description": "what it checks", "sql": "SELECT ..."}},
#     ...
#   ]
# }}
# ```
# """

# AUX_TYPE_DESCRIPTIONS = {
#     'value_check': 'Verify if specific values exist in columns',
#     'count_check': 'Count rows to validate assumptions about data',
#     'schema_explore': 'Explore table relationships and column contents',
#     'result_verify': 'Check intermediate results for multi-step queries',
# }
