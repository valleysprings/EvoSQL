"""
Critic Prompt Templates and Constants.

Contains only raw templates and constants - no logic.
Prompt building functions are in base/critic.py.
"""

# ==============================================================================
# MUTATION TARGETS AND INSTRUCTIONS
# ==============================================================================

# MUTATION_TARGETS = [
#     "SELECT", "FROM", "JOIN", "WHERE", "GROUP_BY", "HAVING",
#     "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY", "GENERAL"
# ]

# MUTATION_INSTRUCTIONS = {
#     "SELECT": "Fix the SELECT clause: add missing columns, remove wrong columns, or fix expressions/aliases.",
#     "FROM": "Fix the FROM clause: add missing tables, remove unnecessary tables, or fix table aliases.",
#     "JOIN": "Fix JOINs: add missing joins, remove unnecessary joins, fix join type (INNER/LEFT/RIGHT), or fix ON conditions.",
#     "WHERE": "Fix the WHERE clause: add missing conditions, remove wrong/extra conditions, or fix filter logic.",
#     "GROUP_BY": "Fix GROUP BY: add missing grouping, remove unnecessary grouping, ensure non-aggregated SELECT columns are grouped.",
#     "HAVING": "Fix HAVING: add post-aggregation filter, remove wrong filter, or fix conditions.",
#     "ORDER_BY": "Fix ORDER BY: add sorting, remove unnecessary sorting, or fix sort direction (ASC/DESC).",
#     "LIMIT": "Fix LIMIT: add limit, remove limit, or fix the limit value.",
#     "AGGREGATION": "Fix aggregation: add COUNT/SUM/AVG/MAX/MIN, remove wrong aggregation, or fix function usage.",
#     "DISTINCT": "Fix DISTINCT: add DISTINCT if needed to remove duplicates, or remove DISTINCT if causing wrong results.",
#     "SUBQUERY": "Fix subquery: add needed subquery, remove unnecessary subquery, or fix subquery structure/logic.",
#     "GENERAL": "Make any necessary improvements: add, modify, or remove SQL parts as needed.",
# }

# ==============================================================================
# SCORING PROMPT TEMPLATES
# ==============================================================================

# SCORE_AND_TARGET_TEMPLATE_NO_GT = """Evaluate this SQL query as a strict SQL teacher.

# {question}

# SQL to evaluate:
# ```sql
# {sql}
# ```

# Precomputed execution evidence: {exec_status}

# ## Reference availability
# No teacher-only reference answer is provided.
# The SQL has already been executed before this prompt was built. Judge semantic correctness from the question, SQL, schema context, and precomputed execution evidence only.

# ## Task
# 1. Score the candidate on the four dimensions below.
# 2. Write a concise issue summary describing what is wrong.

# ## Scoring rubric (0-10 each)

# **alignment** (question→SQL semantic alignment):
# - 10: Every requirement is correctly mapped to SQL
# - 9: Correct answer with only harmless wording/alias/style differences
# - 5-8: Reserved only for near-correct answers with no semantic or execution-evidence conflict; use sparingly
# - <=4: Mostly answers the question but has any minor semantic, output, faithfulness, or execution-result issue
# - <=3: Missing a key requirement, wrong metric/filter/entity, or answering a different question
# - <=2: SQL is unrelated or fundamentally answers a different question

# **schema** (table/column/type correctness):
# - 10: All tables, columns, types perfectly correct
# - 9: Valid schema use with only harmless alias/style differences
# - 5-8: Reserved only for near-perfect schema use with no semantic risk; use sparingly
# - <=4: Minor schema issue, suboptimal table/column choice, or semantically safe but questionable schema choice
# - <=3: Wrong column name used
# - ≤5: Text column missing quotes or int column with quotes
# - ≤4: Wrong table name or missing table

# **logic** (JOIN/WHERE/GROUP BY/aggregation correctness):
# - 10: All clauses logically correct
# - 9: Correct logic with only harmless robustness/style differences
# - 5-8: Reserved only for near-perfect logic with no semantic or execution-evidence conflict; use sparingly
# - <=4: Mostly correct logic with any minor clause, ordering, arithmetic, NULL, or result-faithfulness issue
# - <=3: Wrong JOIN condition
# - ≤5: Missing required WHERE filter
# - ≤4: Wrong aggregation function or missing GROUP BY

# **completeness** (output fully answers the question):
# - 10: Output exactly matches what the question asks
# - 9: Complete answer with only harmless alias/style differences
# - 5-8: Reserved only for near-perfect output with no extra/missing requested information; use sparingly
# - <=4: Mostly complete but has any minor extra column, missing info, output-shape, or result-faithfulness issue
# - <=4: Unnecessary extra columns in output
# - <=4: Missing LIMIT/OFFSET when needed
# - ≤5: Missing required output columns

# Important:
# - Treat `Question` and `Hint` as separate fields. The hint is unique to this question and should be used only as question-specific evidence.
# - Execution success does NOT imply semantic correctness.
# - If execution includes `result_preview=...`, use it as evidence for output shape, NULLs, scalar values, duplicated rows, and implausible aggregates.
# - A query with a wrong metric, wrong aggregation granularity, missing required filter, wrong top/bottom logic, or wrong output columns is not a 9-10 even if it executes.
# - `Percent (%) ...` columns in these datasets are usually decimal rates in [0, 1], not necessarily values multiplied by 100. Do not penalize a decimal percentage/rate merely because it is not multiplied by 100.
# - If the question defines a rate as numerator / denominator, direct computation is safest for exact execution matching. A matching precomputed `Percent (%) ...` column can be semantically equivalent, but check the SQL and result evidence instead of penalizing it automatically.
# - Do not claim a candidate uses a precomputed percentage if its SQL actually computes the numerator / denominator expression.
# - Empty result is a strong negative signal and usually indicates wrong filters, joins, or granularity.
# - Timeout is not an acceptable final candidate and should trigger repair.
# - Scores of 9-10 are rare and require a truly correct query.

# Strict caps:
# - Any minor semantic, schema-choice, logic, output-shape, or execution-result-faithfulness issue: affected dimension <= 4.
# - Wrong metric/numerator/denominator/aggregate: alignment <= 5, logic <= 5, completeness <= 5.
# - Wrong grouping level or duplicated join rows changing the answer: alignment <= 6, logic <= 5, completeness <= 6.
# - Missing or wrong required filter/entity/category: alignment <= 6, logic <= 6, completeness <= 6.
# - Extra selected columns not requested: completeness <= 4; if they change exact-result equivalence, alignment <= 4 and completeness <= 4.
# - Wrong ORDER BY/LIMIT/top-bottom semantics: alignment <= 6, logic <= 6, completeness <= 6.
# - For highest/lowest/top/bottom/oldest/newest questions, missing LIMIT 1 or equivalent scalar MAX/MIN is a material issue unless all tied rows are explicitly requested. Plural nouns alone do not require all ties.
# - If the candidate has a material semantic error, at least one of alignment, logic, or completeness must be <= 4.

# ## Output
# Return exactly this JSON object shape:
# {{
#   "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
#   "issues": "<specific fix needed, or 'none' if correct>"
# }}
# """

SCORE_AND_TARGET_TEMPLATE_WITH_GT = """Evaluate this SQL query as a strict SQL teacher.

Schema:
{schema}

Question: {question}
Hint: {hint}

SQL to evaluate:
```sql
{sql}
```

Precomputed execution evidence: {exec_status}

## Teacher-only reference answer
```sql
{gold_sql}
```

## Task
1. Score the candidate on the four dimensions below.
2. Write a concise issue summary describing what is wrong.

## Hidden-reference rule
Use the teacher-only reference answer only as hidden semantic supervision.
Never reveal, quote, or restate the teacher reference SQL.
Do not leak table aliases, literal values, join structure, or SQL text copied from the reference.
Only summarize discrepancies in natural language.

## Scoring rubric (0-10 each)

**alignment** (question→SQL semantic alignment):
- 10: Every requirement is correctly mapped to SQL
- 9: Correct answer with only harmless wording/alias/style differences
- 5-8: Reserved only for near-correct answers with no semantic or execution-evidence conflict; use sparingly
- <=4: Mostly answers the question but has any minor semantic, output, faithfulness, or execution-result issue
- <=3: Missing a key requirement, wrong metric/filter/entity, or answering a different question
- <=2: SQL is unrelated or fundamentally answers a different question

**schema** (table/column/type correctness):
- 10: All tables, columns, types perfectly correct
- 9: Valid schema use with only harmless alias/style differences
- 5-8: Reserved only for near-perfect schema use with no semantic risk; use sparingly
- <=4: Minor schema issue, suboptimal table/column choice, or semantically safe but questionable schema choice
- <=3: Wrong column name used
- ≤5: Text column missing quotes or int column with quotes
- ≤4: Wrong table name or missing table

**logic** (JOIN/WHERE/GROUP BY/aggregation correctness):
- 10: All clauses logically correct
- 9: Correct logic with only harmless robustness/style differences
- 5-8: Reserved only for near-perfect logic with no semantic or execution-evidence conflict; use sparingly
- <=4: Mostly correct logic with any minor clause, ordering, arithmetic, NULL, or result-faithfulness issue
- <=3: Wrong JOIN condition
- ≤5: Missing required WHERE filter
- ≤4: Wrong aggregation function or missing GROUP BY

**completeness** (output fully answers the question):
- 10: Output exactly matches what the question asks
- 9: Complete answer with only harmless alias/style differences
- 5-8: Reserved only for near-perfect output with no extra/missing requested information; use sparingly
- <=4: Mostly complete but has any minor extra column, missing info, output-shape, or result-faithfulness issue
- <=4: Unnecessary extra columns in output
- <=4: Missing LIMIT/OFFSET when needed
- ≤5: Missing required output columns

Important:
- Treat `Question` and `Hint` as separate fields. The hint is unique to this question and should be used only as question-specific evidence.
- Execution success does NOT imply semantic correctness.
- If execution includes `result_preview=...`, use it as evidence for output shape, NULLs, scalar values, duplicated rows, and implausible aggregates.
- A query with a wrong metric, wrong aggregation granularity, missing required filter, wrong top/bottom logic, or wrong output columns is not a 9-10 even if it executes.
- `Percent (%) ...` columns in these datasets are usually decimal rates in [0, 1], not necessarily values multiplied by 100. Do not penalize a decimal percentage/rate merely because it is not multiplied by 100.
- If the question defines a rate as numerator / denominator, direct computation is safest for exact execution matching. A matching precomputed `Percent (%) ...` column can be semantically equivalent, but check the SQL and result evidence instead of penalizing it automatically.
- Do not claim a candidate uses a precomputed percentage if its SQL actually computes the numerator / denominator expression.
- Empty result is a strong negative signal and usually indicates wrong filters, joins, or granularity.
- Timeout is not an acceptable final candidate and should trigger repair.
- Scores of 9-10 are rare and require a truly correct query.

Strict caps:
- Any minor semantic, schema-choice, logic, output-shape, or execution-result-faithfulness issue: affected dimension <= 4.
- Wrong metric/numerator/denominator/aggregate: alignment <= 5, logic <= 5, completeness <= 5.
- Wrong grouping level or duplicated join rows changing the answer: alignment <= 6, logic <= 5, completeness <= 6.
- Missing or wrong required filter/entity/category: alignment <= 6, logic <= 6, completeness <= 6.
- Extra selected columns not requested: completeness <= 4; if they change exact-result equivalence, alignment <= 4 and completeness <= 4.
- Wrong ORDER BY/LIMIT/top-bottom semantics: alignment <= 6, logic <= 6, completeness <= 6.
- For highest/lowest/top/bottom/oldest/newest questions, missing LIMIT 1 or equivalent scalar MAX/MIN is a material issue unless all tied rows are explicitly requested. Plural nouns alone do not require all ties.
- If the candidate has a material semantic error, at least one of alignment, logic, or completeness must be <= 4.

## Output
Return exactly this JSON object shape:
{{
  "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
  "issues": "<specific fix needed, or 'none' if correct>"
}}
"""


GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE = """Evaluate a batch of SQL candidates as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question: {question}
Hint: {hint}

## Prior cumulative summary
{prior_cumulative_summary}

Use the prior summary only as short context. Current SQL and execution evidence are authoritative.

## Candidate SQL and Precomputed Execution Evidence
{mode_note}
{candidates_block}

## Task
For each candidate (or cluster representative), classify execution, score four dimensions, and write a concrete issue.
No teacher-only reference answer is available. The SQL has already been executed; do not invent execution results.
Treat `Question` and `Hint` as separate fields. The hint is unique to this question and should be used only as question-specific evidence.
When the candidate is wrong, `issues` must name both the problem and the repair. Prefer this format: `"problem: ...; fix: ..."`.

Note: When scoring clusters, identical execution results should receive identical scores. Do not score the same result multiple times with different values.

## Score fields
- `alignment`: maps the natural-language question to the SQL, including metric, entity, filters, requested outputs, and execution-result faithfulness.
- `schema`: valid SQLite tables/columns/aliases/literals and appropriate schema fields.
- `logic`: joins, filters, grouping, aggregation, arithmetic, ordering, LIMIT, and NULL/zero handling.
- `completeness`: returns exactly the requested columns/rows/shape, no missing or extra output.

Use integer scores from -1 to 10. Scores 9-10 require a truly correct query. If any material or minor semantic/output/result issue exists, the affected dimension should be <= 4. Do not use 7-8 for "mostly correct with an issue".

## Hard caps
- `error`: All fields set to {execution_error_score}.
- `timeout`: All fields set to {execution_timeout_score}.
- `valid_empty`: All fields set to {execution_valid_empty_score}.
- Wrong metric, numerator/denominator, aggregate, granularity, required filter/entity/category, requested output columns, or top/bottom direction/LIMIT: affected alignment/logic/completeness <= 4.
- Extra selected columns not requested: completeness <= 4; if exact-result equivalence changes, alignment <= 4 too.
- Highest/lowest/top/bottom/oldest/newest usually needs MAX/MIN or ORDER BY ... LIMIT 1. Return all ties only if explicitly requested; plural nouns alone do not require all ties.
- Even for `error`, `timeout`, or `valid_empty`, do not only state the failure type. Include a repair hint in `issues` so the next generator round can fix it.

## Few-shot calibration examples
Example 1: Rate/percent columns.
Question says "rate = numerator / denominator". A candidate using a matching stored percentage/rate decimal column may be semantically valid because such columns are often stored as decimals like 0.3 or 0.8295. Do not penalize it just because it is not multiplied by 100. If another candidate computes `numerator / denominator`, do not claim it uses a precomputed percent column.

Example 2: Extrema.
Question: "Which items have the highest value? List item id and name."
- `SELECT item_id, name FROM items ORDER BY value DESC;` is wrong/incomplete: it returns the full sorted table, not the top answer. Cap logic/completeness <= 4.
- `SELECT item_id, name FROM items ORDER BY value DESC LIMIT 1;` is correct unless the question explicitly asks for all ties.

Example 3: Requested outputs.
Question asks for columns A and B. Returning A and B in a different order is acceptable if evaluation is column-invariant. But omitting B, returning the wrong column C, or adding unrelated helper columns should lower completeness.

Example 4: Execution evidence.
If result_preview is empty, wrong shape, NULL where a concrete answer is expected, duplicated by a join, or conflicts with the requested scalar/listing form, penalize alignment/logic/completeness even if SQL executes.

Example 5: Candidate independence.
Do not copy identical issues or scores across candidates unless their SQL and execution behavior are truly equivalent.

## Cumulative summary
Return `cumulative_summary`. Keep only: execution pattern; recurring issue pattern; repair guidance. Do not include SQL code.

## Output
Return exactly one valid JSON object:
{{
  "cumulative_summary": "<Detailed updated summary>",
  "evaluations": [
    {{
      "candidate_index": 1,
      "execution_assessment": "valid_nonempty | valid_empty | error | timeout",
      "scores": {{"alignment": <-1..10>, "schema": <-1..10>, "logic": <-1..10>, "completeness": <-1..10>}},
      "issues": "<problem plus concrete fix, or 'none' if correct>"
    }}
  ]
}}
"""


GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_1_SCORE = """Evaluate a batch of SQL candidates as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question: {question}
Hint: {hint}

## Prior cumulative summary
{prior_cumulative_summary}

Use the prior summary only as short context. Current SQL and execution evidence are authoritative.

## Candidate SQL and Precomputed Execution Evidence
{mode_note}
{candidates_block}

## Task
For each candidate (or cluster representative), classify execution, assign one scalar quality score, and write a concrete issue.
No teacher-only reference answer is available. The SQL has already been executed; do not invent execution results.
Treat `Question` and `Hint` as separate fields. The hint is unique to this question and should be used only as question-specific evidence.
When the candidate is wrong, `issues` must name both the problem and the repair. Prefer this format: `"problem: ...; fix: ..."`.

Note: When scoring clusters, identical execution results should receive identical scores. Do not score the same result multiple times with different values.

## Score field
- `score`: overall Text-to-SQL correctness and usefulness, including natural-language alignment, schema validity, SQL logic, requested output shape, and execution-result faithfulness.

Use an integer score from -1 to 10. Scores 9-10 require a truly correct query. If any material or minor semantic/output/result issue exists, `score` should be <= 4. Do not use 7-8 for "mostly correct with an issue".

## Hard caps
- `error`: score set to {execution_error_score}.
- `timeout`: score set to {execution_timeout_score}.
- `valid_empty`: score set to {execution_valid_empty_score}.
- Wrong metric, numerator/denominator, aggregate, granularity, required filter/entity/category, requested output columns, or top/bottom direction/LIMIT: score <= 4.
- Extra selected columns not requested: score <= 4; if exact-result equivalence changes, score <= 4 too.
- Highest/lowest/top/bottom/oldest/newest usually needs MAX/MIN or ORDER BY ... LIMIT 1. Return all ties only if explicitly requested; plural nouns alone do not require all ties.
- Even for `error`, `timeout`, or `valid_empty`, do not only state the failure type. Include a repair hint in `issues` so the next generator round can fix it.

## Few-shot calibration examples
Example 1: Rate/percent columns.
Question says "rate = numerator / denominator". A candidate using a matching stored percentage/rate decimal column may be semantically valid because such columns are often stored as decimals like 0.3 or 0.8295. Do not penalize it just because it is not multiplied by 100. If another candidate computes `numerator / denominator`, do not claim it uses a precomputed percent column.

Example 2: Extrema.
Question: "Which items have the highest value? List item id and name."
- `SELECT item_id, name FROM items ORDER BY value DESC;` is wrong/incomplete: it returns the full sorted table, not the top answer. Cap score <= 4.
- `SELECT item_id, name FROM items ORDER BY value DESC LIMIT 1;` is correct unless the question explicitly asks for all ties.

Example 3: Requested outputs.
Question asks for columns A and B. Returning A and B in a different order is acceptable if evaluation is column-invariant. But omitting B, returning the wrong column C, or adding unrelated helper columns should lower score.

Example 4: Execution evidence.
If result_preview is empty, wrong shape, NULL where a concrete answer is expected, duplicated by a join, or conflicts with the requested scalar/listing form, lower score even if SQL executes.

Example 5: Candidate independence.
Do not copy identical issues or scores across candidates unless their SQL and execution behavior are truly equivalent.

## Cumulative summary
Return `cumulative_summary`. Keep only: execution pattern; recurring issue pattern; repair guidance. Do not include SQL code.

## Output
Return exactly one valid JSON object:
{{
  "cumulative_summary": "<Detailed updated summary>",
  "evaluations": [
    {{
      "candidate_index": 1,
      "execution_assessment": "valid_nonempty | valid_empty | error | timeout",
      "score": <-1..10>,
      "issues": "<problem plus concrete fix, or 'none' if correct>"
    }}
  ]
}}
"""


# ==============================================================================
# CLUSTER CRITIC TEMPLATE
# Contrastive evaluation: input is execution-equivalent clusters, not individual candidates.
# Task: eliminate wrong clusters by finding fatal semantic errors, output surviving cluster index.
# ==============================================================================

CLUSTER_CRITIC_TEMPLATE = """You are an extremely strict SQL auditor. Your job is to eliminate wrong answer clusters by finding fatal semantic errors — NOT to score them.

Schema:
{schema}

Question: {question}
Hint: {hint}

## {num_clusters} Execution-Equivalent Clusters
Each cluster groups SQL queries that return the same result. Cluster size = number of candidates that agreed on this result.

{clusters_block}

## Prior cumulative summary
{prior_cumulative_summary}

Use the prior summary only as context. Current execution evidence is authoritative.

## Elimination Task
For each cluster, check for fatal errors only. A fatal error is one that makes the result definitively wrong:
1. **Wrong columns**: Does the result shape match what the question asks for? (e.g., question asks for name+count but cluster returns only count)
2. **Wrong row count**: Does the question ask for top-1/scalar but the cluster returns multiple rows? Or vice versa?
3. **Wrong filter**: Does the result contain rows that should be excluded, or miss rows that should be included?
4. **Empty result**: Almost always wrong unless the question semantically expects no rows.

Do NOT eliminate a cluster for style, alias, or minor differences. Only eliminate for fatal semantic mismatches.

## Cumulative summary
Return `cumulative_summary`. Keep only: which clusters were eliminated and why; recurring error patterns; repair guidance for the next generation round. Do not include SQL code.

## Output
Return exactly one valid JSON object:
{{
  "cumulative_summary": "<updated summary: eliminated clusters + reasons + repair guidance>",
  "reasoning": "<step-by-step elimination reasoning, one line per cluster>",
  "surviving_clusters": [<list of cluster indices that passed elimination, e.g. [1, 3]>],
  "best_cluster": <single cluster index you are most confident is correct>
}}
"""


def build_cluster_critic_prompt(
    schema: str,
    question: str,
    hint: str,
    cluster_reps: list,
    cluster_sizes: list,
    exec_status_fn,
    prior_cumulative_summary: str = "",
) -> str:
    parts = []
    for i, (rep, size) in enumerate(zip(cluster_reps, cluster_sizes), 1):
        exec_status = exec_status_fn(rep.exec_info)
        parts.append(
            f"### Cluster {i} (size={size})\n"
            f"SQL:\n```sql\n{rep.sql}\n```\n"
            f"Execution: {exec_status}\n"
        )

    return CLUSTER_CRITIC_TEMPLATE.format(
        schema=schema,
        question=question,
        hint=hint,
        num_clusters=len(cluster_reps),
        clusters_block="\n".join(parts).strip(),
        prior_cumulative_summary=prior_cumulative_summary or "None yet.",
    )


# ==============================================================================
# REWARD MODEL CANDIDATE PROMPT
# ==============================================================================

PAIRWISE_REWARD_CANDIDATE_TEMPLATE = """You are a reward judge for Text-to-SQL candidate selection.

## Task
Classify execution and judge candidate quality.
No teacher-only reference answer is available. The SQL has already been executed; do not invent execution results.
Treat `Question` and `Hint` as separate fields. The hint is unique to this question and should be used only as question-specific evidence.

Given the original task and one executable SQL candidate, judge how well the candidate answers the user's question exactly.

Judge strictly on:
- requested output columns and order
- required joins and table relationships
- exact filter values and casing
- aggregation/grouping/order/limit semantics
- whether extra columns or extra rows make the answer wrong
- whether execution evidence shape matches the question

Original task:
{question}

Candidate:
```sql
{sql}
```
Execution evidence: {exec_info}

## Few-shot calibration examples
Example 1: Rate/percent columns.
Question says "rate = numerator / denominator". A candidate using a matching stored percentage/rate decimal column may be semantically valid because such columns are often stored as decimals like 0.3 or 0.8295. Do not penalize it just because it is not multiplied by 100. If another candidate computes `numerator / denominator`, do not claim it uses a precomputed percent column.

Example 2: Extrema.
Question: "Which items have the highest value? List item id and name."
- A candidate that returns the full sorted table is lower quality because it does not return the top answer.
- A candidate that orders correctly and uses `LIMIT 1` should receive a higher reward unless the question explicitly asks for all ties.

Example 3: Requested outputs.
Question asks for columns A and B. Returning A and B in a different order is acceptable if evaluation is column-invariant. But omitting B, returning the wrong column C, or adding unrelated helper columns should lower the overall reward.

Example 4: Execution evidence.
If result_preview is empty, wrong shape, NULL where a concrete answer is expected, duplicated by a join, or conflicts with the requested scalar/listing form, lower the overall reward even if SQL executes.

Example 5: Candidate independence.
Judge each candidate independently. Assign the scalar reward from this candidate's SQL and execution evidence only; do not assume two candidates deserve the same reward unless their SQL and execution behavior are truly equivalent.

## Output
"""
