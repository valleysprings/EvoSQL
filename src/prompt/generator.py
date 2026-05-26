"""
Generator Prompt Templates and Constants.

Contains only raw templates and constants - no logic.
Prompt building functions are in base/generator.py.
"""

# ==============================================================================
# ELICIT PROMPT
# ==============================================================================

# GENERATION_INSTRUCTIONS = '''Think step by step, then output your final SQL in ```sql``` blocks like this:

# Before writing the final SQL, check:
# - Treat `Question` and `Hint` as separate fields. The hint is unique to this question and should be used only as question-specific evidence.
# - For highest/lowest/top/bottom/oldest/newest questions, use MAX/MIN or ORDER BY ... LIMIT 1 unless the question explicitly asks for all tied rows. Plural nouns alone, such as "which districts have the highest", usually still mean top-1.
# - Return only the requested columns, in the requested order.
# - Percent/rate values may be stored as decimal fractions such as 0.3 or 0.9049. Do not multiply by 100 unless asked.
# - If the question defines a rate as numerator / denominator, prefer computing that ratio directly; otherwise a matching `Percent (%) ...` column can be used as the decimal rate.
# - Prefer stable ID joins over name joins when schema keys are available.

# ```sql
# SELECT column FROM table WHERE condition;
# ```'''


# GENERATION_INSTRUCTIONS = '''You are solving a text-to-SQL task.

# Use the Schema, Question, and Hint as the only trusted sources.
# The Hint is question-specific evidence, not a general rule.

# Before producing SQL, internally verify:
# 1. What entity/rows are being asked for.
# 2. What exact output columns are requested, and their order.
# 3. What filters are explicitly required by the Question or strongly supported by the Hint.
# 4. What aggregation, ordering, or limit is required.
# 5. Whether joins should use stable key columns rather than names.
# 6. Whether numeric fields represent raw values, fractions, percentages, counts, dates, or IDs.

# Important rules:
# - Do not invent tables, columns, filters, or joins not supported by the schema/question/hint.
# - Do not preserve an existing SQL pattern unless it is supported by the original Question and Hint.
# - Match the requested row cardinality and granularity.
# - Use ordering, aggregation, grouping, or limits only when required by the question.
# - Return only the requested columns, in the requested order.
# - Percent/rate values may be stored as decimal fractions such as 0.3 or 0.9049. Do not multiply by 100 unless asked.
# - If the question defines a rate as numerator / denominator, compute that ratio directly.
# - Prefer ID/key joins over name joins when schema keys are available.
# - Avoid SELECT *.
# - Avoid unnecessary DISTINCT unless duplicates are semantically impossible to avoid otherwise.
# - If comparing values, ensure the comparison direction matches the question.

# Output exactly one SQL query in a single ```sql``` block.
# Do not output reasoning, assumptions, comments, or validation text.

# ```sql
# SELECT column FROM table WHERE condition;
# ```'''


GENERATION_INSTRUCTIONS = '''You are solving a text-to-SQL task.

Use only the Schema, Question, and Hint.
Treat Question and Hint as separate fields. The Hint is unique to this question and should be used only as question-specific evidence.

Think step by step before writing the SQL. It is useful to consider alternative valid SQL formulations, but the final answer should contain one executable query.

In your reasoning, verify:
- The target entity or rows.
- The exact requested output columns and their order.
- Required filters from the Question or Hint.
- Required joins, preferably using stable ID/key columns.
- Required aggregation, grouping, ordering, HAVING, or LIMIT.
- The requested cardinality: one row, multiple rows, grouped rows, or one aggregate value.
- Whether numeric fields are raw values, fractions, percentages, counts, dates, or IDs.

Rules:
- Do not invent tables, columns, filters, joins, or calculations.
- Do not copy a SQL pattern unless it is supported by this Question and Hint.
- Return only the requested columns, in the requested order.
- Avoid SELECT *.
- Avoid unnecessary DISTINCT.
- If the question gives an exact literal value, especially a quoted string, use exact equality unless it explicitly asks for substring, prefix, fuzzy, or pattern matching. Do not broaden exact literals with LIKE, TRIM, CAST, LOWER, or NULL handling unless the question or schema evidence requires it.
- Preserve the requested result shape exactly: do not add helper columns, duplicate columns, IDs, names, or aliases that were not requested.
- For highest/lowest/top/bottom/count questions, aggregate over the exact requested entity. Do not replace a join-based count with UNION/UNION ALL or a different counting unit unless the question requires that interpretation.
- Use WHERE for base-row filters and HAVING for aggregate filters.
- Be careful with row cardinality for superlatives and with the scale/formula of rates or percentages.

Output format:
Reasoning:
<brief step-by-step reasoning>

Final SQL:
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
# AGGREGATED_MUTATION_TEMPLATE = """Schema:
# {schema}

# Question: {question}
# Hint: {hint}

# {summary_section}

# ## {num_candidates} Candidate Cards
# Each card contains the current SQL, its execution summary, and the critic issue summary.

# {candidates_section}

# Synthesize the strongest ideas across the cards internally. Fix the diagnosed issues and output exactly ONE refined SQL in ```sql``` tags.
# Do not write analysis, reasoning, explanations, assumptions, or validation text.

# Checklist for the refined SQL:
# - Treat `Question` and `Hint` as separate fields. Use the hint only as evidence for this exact question.
# - Highest/lowest/top/bottom/oldest/newest usually needs MAX/MIN or ORDER BY ... LIMIT 1; use a MAX/MIN subquery only when all tied rows are explicitly requested.
# - Keep the exact requested output columns and order.
# - Percent/rate columns can be decimal fractions. Compute explicit numerator / denominator formulas directly when the question provides them.

# ```sql
# SELECT column FROM table WHERE condition;
# ```
# """

# AGGREGATED_MUTATION_TEMPLATE = """Schema:
# {schema}

# Question:
# {question}

# Hint:
# {hint}

# {summary_section}

# ## Candidate Cards
# Each card may contain both useful evidence and serious mistakes.
# The execution summary shows behavior, not semantic correctness.
# The critic issue summary is useful but may be incomplete or wrong.
# Do not trust a candidate merely because it executed successfully.
# Do not merge SQL fragments unless each fragment is supported by the Schema, Question, and Hint.

# {candidates_section}

# ## Task
# Produce exactly ONE corrected SQL query.

# Decision protocol to follow internally:
# 1. Re-read the original Question and Hint first.
# 2. Identify the requested output columns and row granularity.
# 3. Check each candidate only as a source of possible ideas, not as truth.
# 4. Reject candidate logic that uses unsupported filters, wrong joins, wrong aggregation, wrong ordering, wrong limit, or wrong output columns.
# 5. Prefer the simplest SQL that directly answers the question.
# 6. Make the smallest necessary semantic change from the best-supported candidate, unless it is fundamentally wrong.

# SQL construction constraints:
# - Treat the Question and Hint as separate fields.
# - Use the Hint only as evidence for this specific question.
# - Use schema-defined keys for joins when available.
# - Return only the requested columns, in the requested order.
# - Match the requested row cardinality and granularity.
# - Use ordering, aggregation, grouping, or limits only when required by the question.
# - Preserve the numeric scale implied by the schema and question.
# - If the question explicitly defines a formula, compute that formula directly.
# - Do not add DISTINCT, GROUP BY, HAVING, filters, joins, or extra output columns unless required.
# - Do not output analysis or explanation.

# Return only one fenced SQL block and no other text.

# ```sql
# SELECT column FROM table WHERE condition;
# ```
# """

AGGREGATED_MUTATION_TEMPLATE = """Schema:
{schema}

Question:
{question}

Hint:
{hint}

{summary_section}

## Candidate Cards
Each card may contain both useful evidence and serious mistakes.
The execution summary shows behavior, not semantic correctness.
The critic issue summary is useful but may be incomplete or wrong.
Do not trust a candidate merely because it executed successfully.
Do not merge SQL fragments unless each fragment is supported by the Schema, Question, and Hint.

{candidates_section}

## Task
Produce exactly ONE corrected SQL query.

Think step by step before writing the final SQL.

Reasoning protocol:
1. Re-read the original Question and Hint first.
2. Identify the requested output columns and row granularity.
3. Identify the required tables, joins, filters, aggregation, ordering, and limits.
4. Compare candidates as possible evidence, not as truth.
5. Reject candidate logic that uses unsupported filters, wrong joins, wrong aggregation, wrong ordering, wrong limit, or wrong output columns.
6. Prefer the simplest SQL that directly answers the Question.
7. Prefer a small correction to a well-supported candidate, but rewrite from scratch if all candidates share the same semantic error.

SQL construction constraints:
- Treat the Question and Hint as separate fields.
- Use the Hint only as evidence for this specific question.
- Use schema-defined keys for joins when available.
- Return only the requested columns, in the requested order.
- Match the requested row cardinality and granularity.
- Use ordering, aggregation, grouping, or limits only when required by the question.
- Preserve the numeric scale implied by the schema and question.
- If the question explicitly defines a formula, compute that formula directly.
- Do not add DISTINCT, GROUP BY, HAVING, filters, joins, or extra output columns unless required.

Output format:
Reasoning:
<brief step-by-step reasoning>

Final SQL:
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

# CLUSTER_AGGREGATION_TEMPLATE = """Schema:
# {schema}

# Question: {question}
# Hint: {hint}

# ## {num_clusters} Execution-Equivalent Clusters
# Each cluster groups SQLs that return the same result. Cluster size = number of candidates that agreed on this result.

# {clusters_section}

# ## Most Confident Cluster
# Cluster {best_cluster} is currently the most likely correct answer based on prior elimination analysis.

# {cumulative_summary_section}

# ## Task
# Internally compare clusters for fatal semantic errors (wrong columns, wrong row count, wrong filter, empty result). Then generate ONE improved SQL that fixes any remaining issues in the most confident cluster, or adopts a better cluster if the analysis reveals it.
# Do not write the elimination analysis. Return only one fenced SQL block and no other text.

# Checklist:
# - Treat `Question` and `Hint` as separate fields. Use the hint only as evidence for this exact question.
# - Highest/lowest/top/bottom/oldest/newest usually needs MAX/MIN or ORDER BY ... LIMIT 1.
# - Keep the exact requested output columns and order.
# - Percent/rate columns can be decimal fractions.

# ```sql
# SELECT column FROM table WHERE condition;
# ```
# """

# CLUSTER_AGGREGATION_TEMPLATE = """Schema:
# {schema}

# Question:
# {question}

# Hint:
# {hint}

# ## Execution-Equivalent Clusters
# Each cluster groups SQLs that returned the same execution result.
# Cluster size only indicates agreement among candidates, not correctness.

# {clusters_section}

# ## Tentative Prior
# Cluster {best_cluster} was previously considered most plausible, but it may still be wrong.

# {cumulative_summary_section}

# ## Task
# Generate exactly ONE final SQL query.

# Internal decision protocol:
# 1. Treat Schema, Question, and Hint as more reliable than cluster size.
# 2. Check whether the tentative cluster has fatal semantic errors:
#    - wrong output columns
#    - wrong row granularity
#    - wrong filter
#    - wrong join
#    - wrong aggregation
#    - wrong ordering or limit
#    - empty result when the question expects an answer
# 3. If the tentative cluster is semantically supported, repair it minimally.
# 4. If another cluster is better supported by the original task, adopt that logic.
# 5. If all clusters are flawed, write a new SQL from the original Schema, Question, and Hint.

# SQL construction constraints:
# - Treat the Question and Hint as separate fields.
# - Use the Hint only as evidence for this specific question.
# - Use schema-defined keys for joins when available.
# - Return only the requested columns, in the requested order.
# - Match the requested row cardinality and granularity.
# - Use ordering, aggregation, grouping, or limits only when required by the question.
# - Preserve the numeric scale implied by the schema and question.
# - If the question explicitly defines a formula, compute that formula directly.
# - Do not add DISTINCT, GROUP BY, HAVING, filters, joins, or extra output columns unless required.

# Return only one fenced SQL block and no other text.

# ```sql
# SELECT column FROM table WHERE condition;
# ```
# """

CLUSTER_AGGREGATION_TEMPLATE = """Schema:
{schema}

Question:
{question}

Hint:
{hint}

## Execution-Equivalent Clusters
Each cluster groups SQLs that returned the same execution result.
Cluster size only indicates agreement among candidates, not correctness.
Execution equivalence does not guarantee semantic correctness.

{clusters_section}

## Tentative Prior
Cluster {best_cluster} was previously considered most plausible, but it may still be wrong.

{cumulative_summary_section}

## Task
Generate exactly ONE final SQL query.

Think step by step before writing the final SQL.
Use the clusters as possible evidence, not as truth.

Reasoning protocol:
1. Reconstruct the intended answer from the original Question and Hint.
2. Identify the requested output columns, their order, row granularity, and result count.
3. Identify the required tables, joins, filters, aggregation, grouping, ordering, and limits.
4. Treat Schema, Question, and Hint as more reliable than cluster size or tentative prior.
5. Check whether the tentative cluster has fatal semantic errors:
   - wrong output columns
   - wrong row granularity
   - wrong filter
   - wrong join
   - wrong aggregation
   - wrong ordering or limit
   - empty result when the question expects an answer
6. If the tentative cluster is semantically supported, repair it minimally.
7. If another cluster is better supported by the original task, adopt that logic.
8. If all clusters are flawed, write a new SQL from the original Schema, Question, and Hint.

SQL construction constraints:
- Treat the Question and Hint as separate fields.
- Use the Hint only as evidence for this specific question.
- Use schema-defined keys for joins when available.
- Return only the requested columns, in the requested order.
- Match the requested row cardinality and granularity.
- Use ordering, aggregation, grouping, or limits only when required by the question.
- Preserve the numeric scale implied by the schema and question.
- If the question explicitly defines a formula, compute that formula directly.
- Do not add DISTINCT, GROUP BY, HAVING, filters, joins, calculations, or extra output columns unless required.
- Prefer a simple direct query over a complex query with extra assumptions.

Output format:
Reasoning:
Briefly explain the intended answer, whether the tentative cluster is supported or flawed, whether another cluster is better, and the final SQL structure.

Final SQL:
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

# Self-evolve aggregation. Keep this front matter aligned with
# AGGREGATED_MUTATION_TEMPLATE; only per-card evidence differs.
# SELF_AGGREGATION_TEMPLATE = """Schema:
# {schema}

# Question: {question}
# Hint: {hint}

# ## {num_candidates} Candidate Cards
# {card_description}

# {candidate_blocks}

# Synthesize the strongest ideas across the cards internally. Fix likely semantic mistakes and output exactly ONE refined SQL in ```sql``` tags.
# Do not write analysis, reasoning, explanations, assumptions, or validation text.

# Checklist for the refined SQL:
# - Treat `Question` and `Hint` as separate fields. Use the hint only as evidence for this exact question.
# - Highest/lowest/top/bottom/oldest/newest usually needs MAX/MIN or ORDER BY ... LIMIT 1; use a MAX/MIN subquery only when all tied rows are explicitly requested.
# - Keep the exact requested output columns and order.
# - Percent/rate columns can be decimal fractions. Compute explicit numerator / denominator formulas directly when the question provides them.

# ```sql
# SELECT column FROM table WHERE condition;
# ```
# """

# SELF_AGGREGATION_TEMPLATE = """Schema:
# {schema}

# Question:
# {question}

# Hint:
# {hint}

# ## Candidate Cards
# {card_description}

# {candidate_blocks}

# ## Task
# Produce exactly ONE improved SQL query.

# Internal repair protocol:
# 1. Reconstruct the intended answer from the original Question and Hint.
# 2. Use candidates only to identify possible tables, joins, filters, and aggregations.
# 3. Do not copy candidate SQL blindly.
# 4. Keep only candidate components that are directly supported by the Schema, Question, and Hint.
# 5. Prefer a simple, direct query over a complex query with extra assumptions.
# 6. If candidates disagree, choose the logic best supported by the original task, not the majority.

# Checklist:
# - Correct output columns and order.
# - Correct row granularity.
# - Correct filters and value matching.
# - Correct joins using keys when available.
# - Correct aggregation and grouping.
# - Correct ordering direction and result count when ordering or limiting is required.
# - Correct treatment of rates, percentages, dates, and units.
# - No unsupported DISTINCT, GROUP BY, HAVING, or extra joins.

# Return only one SQL query in one ```sql``` block.
# Do not output reasoning, assumptions, comments, or validation text.

# ```sql
# SELECT column FROM table WHERE condition;
# ```
# """

SELF_AGGREGATION_TEMPLATE = """Schema:
{schema}

Question:
{question}

Hint:
{hint}

## Candidate Cards
{card_description}

{candidate_blocks}

## Task
Produce exactly ONE improved SQL query.

Think step by step before writing the final SQL.

Reasoning protocol:
1. Reconstruct the intended answer from the original Question and Hint.
2. Identify the requested output columns and their order.
3. Identify the requested row granularity and result count.
4. Identify which tables, joins, filters, aggregation, grouping, ordering, and limits are actually required.
5. Use candidates only as possible evidence for tables, joins, filters, and aggregations.
6. Do not copy candidate SQL blindly.
7. Keep only candidate components that are directly supported by the Schema, Question, and Hint.
8. If candidates disagree, choose the logic best supported by the original task, not the majority.
9. Prefer a simple, direct query over a complex query with extra assumptions.

SQL checklist:
- Correct output columns and order.
- Correct row granularity.
- Correct filters and value matching.
- Correct joins using schema keys when available.
- Correct aggregation and grouping.
- Correct ordering direction and result count when ordering or limiting is required.
- Correct treatment of rates, percentages, dates, and units.
- No unsupported DISTINCT, GROUP BY, HAVING, filters, calculations, or extra joins.

Output format:
Reasoning:
Briefly explain the intended answer, the useful candidate components, the rejected mistakes, and the final SQL structure.

Final SQL:
```sql
SELECT column FROM table WHERE condition;
```
"""



def build_none_exec_aggregate_prompt(
    schema: str,
    question: str,
    hint: str,
    candidate_blocks: str,
    num_candidates: int,
) -> str:
    """Build the non-exec self-evolve aggregation user prompt."""
    return SELF_AGGREGATION_TEMPLATE.format(
        schema=schema,
        question=question.strip(),
        hint=hint,
        num_candidates=num_candidates,
        card_description="Each card contains the current SQL.",
        candidate_blocks=candidate_blocks,
    )


def build_exec_aggregate_prompt(
    schema: str,
    question: str,
    hint: str,
    candidate_blocks: str,
    use_cluster_mode: bool = False,
    num_candidates: int = 0,
) -> str:
    """Build the exec-based self-evolve aggregation user prompt."""
    card_description = (
        "Each card contains one representative SQL and execution summary for a distinct execution-result cluster. "
        "Cluster agreement is useful evidence but does not guarantee correctness."
        if use_cluster_mode
        else "Each card contains the current SQL and its execution summary."
    )
    return SELF_AGGREGATION_TEMPLATE.format(
        schema=schema,
        question=question.strip(),
        hint=hint,
        num_candidates=num_candidates,
        card_description=card_description,
        candidate_blocks=candidate_blocks,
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
#     {{"purpose": "{aux_type}", "description": "what it validates", "sql": "SELECT ..."}},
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
