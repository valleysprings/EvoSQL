"""
Critic Prompt Templates and Constants.

Contains only raw templates and constants - no logic.
Prompt building functions are in base/critic.py.
Router templates (experience mode) are in prompt/router.py.
"""

# ==============================================================================
# MUTATION TARGETS AND INSTRUCTIONS
# ==============================================================================

MUTATION_TARGETS = [
    "SELECT", "FROM", "JOIN", "WHERE", "GROUP_BY", "HAVING",
    "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY", "GENERAL"
]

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
}

# ==============================================================================
# SCORING PROMPT TEMPLATES
# ==============================================================================

SCORE_AND_TARGET_TEMPLATE_NO_GT = """Evaluate this SQL query as a strict SQL teacher.

{question}

SQL to evaluate:
```sql
{sql}
```

Execution: {exec_status}

## Reference availability
No teacher-only reference answer is provided.
Judge semantic correctness from the question and execution evidence only.

## Task
1. Score the candidate on the four dimensions below.
2. Write a concise issue summary describing what is wrong.

## Scoring rubric (0-10 each)

**alignment** (question→SQL semantic alignment):
- 10: Every requirement is correctly mapped to SQL
- 7-8: Most requirements correct, 1 minor omission or extra output
- 4-6: Missing a key requirement, or answering a different question
- 0-3: SQL is unrelated to the question

**schema** (table/column/type correctness):
- 10: All tables, columns, types perfectly correct
- 7-8: Minor issue (e.g., suboptimal column choice but still works)
- ≤6: Wrong column name used
- ≤5: Text column missing quotes or int column with quotes
- ≤4: Wrong table name or missing table

**logic** (JOIN/WHERE/GROUP BY/aggregation correctness):
- 10: All clauses logically correct
- 7-8: Minor logic issue (e.g., ASC vs DESC)
- ≤6: Wrong JOIN condition
- ≤5: Missing required WHERE filter
- ≤4: Wrong aggregation function or missing GROUP BY

**completeness** (output fully answers the question):
- 10: Output exactly matches what the question asks
- 7-8: Mostly complete, minor extra or missing info
- ≤7: Unnecessary extra columns in output
- ≤6: Missing LIMIT/OFFSET when needed
- ≤5: Missing required output columns

Important:
- Execution success does NOT imply semantic correctness.
- Empty result is a strong negative signal and usually indicates wrong filters, joins, or granularity.
- Timeout is not an acceptable final candidate and should trigger repair.
- Scores of 9-10 are rare and require a truly correct query.

## Output
```json
{{
  "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
  "issues": "<specific fix needed, or 'none' if correct>"
}}
```
"""

SCORE_AND_TARGET_TEMPLATE_WITH_GT = """Evaluate this SQL query as a strict SQL teacher.

{question}

SQL to evaluate:
```sql
{sql}
```

Execution: {exec_status}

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
- 7-8: Most requirements correct, 1 minor omission or extra output
- 4-6: Missing a key requirement, or answering a different question
- 0-3: SQL is unrelated to the question

**schema** (table/column/type correctness):
- 10: All tables, columns, types perfectly correct
- 7-8: Minor issue (e.g., suboptimal column choice but still works)
- ≤6: Wrong column name used
- ≤5: Text column missing quotes or int column with quotes
- ≤4: Wrong table name or missing table

**logic** (JOIN/WHERE/GROUP BY/aggregation correctness):
- 10: All clauses logically correct
- 7-8: Minor logic issue (e.g., ASC vs DESC)
- ≤6: Wrong JOIN condition
- ≤5: Missing required WHERE filter
- ≤4: Wrong aggregation function or missing GROUP BY

**completeness** (output fully answers the question):
- 10: Output exactly matches what the question asks
- 7-8: Mostly complete, minor extra or missing info
- ≤7: Unnecessary extra columns in output
- ≤6: Missing LIMIT/OFFSET when needed
- ≤5: Missing required output columns

Important:
- Execution success does NOT imply semantic correctness.
- Empty result is a strong negative signal and usually indicates wrong filters, joins, or granularity.
- Timeout is not an acceptable final candidate and should trigger repair.
- Scores of 9-10 are rare and require a truly correct query.

## Output
```json
{{
  "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
  "issues": "<specific fix needed, or 'none' if correct>"
}}
```
"""


# GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT = """Evaluate a batch of SQL candidates as a strict SQL teacher.

# {question}

# ## Prior cumulative summary
# {prior_cumulative_summary}

# ## Candidates
# {candidates_block}

# ## Reference availability
# No teacher-only reference answer is provided.
# Judge semantic correctness from the question and execution evidence only.

# ## Task
# For each candidate:
# 1. Score the candidate on the four dimensions below.
# 2. Write a concise issue summary describing what is wrong.

# Important:
# - Execution success does NOT imply semantic correctness.
# - Empty result is a strong negative signal and usually indicates wrong filters, joins, or granularity.
# - Timeout is not an acceptable final candidate and should trigger repair.
# - Scores of 9-10 are rare and require a truly correct query.

# ## Cumulative summary update rule
# - You must always return `cumulative_summary`.
# - If the prior cumulative summary is `None yet.`, this is the first round. Initialize `cumulative_summary` from the current batch only.
# - Otherwise, update the prior cumulative summary instead of rewriting it from scratch.
# - Keep it short and operational. Organize it in this order:
#   1. execution pattern
#   2. recurring issue patterns
#   3. carry-forward repair guidance for the next generator round
# - Do not include SQL code. Do not mention hidden references. Do not output extra sections outside the JSON.

# ## Output
# ```json
# {{
#   "cumulative_summary": "<updated cumulative summary across all rounds so far for this problem>",
#   "evaluations": [
#     {{
#       "candidate_index": 1,
#       "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
#       "issues": "<specific fix needed, or 'none' if correct>"
#     }}
#   ]
# }}
# ```
# """


GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT = """Evaluate a batch of SQL candidates as a strict SQL teacher.

{question}

## Prior cumulative summary
{prior_cumulative_summary}

## Candidates
{candidates_block}

## Reference availability
No teacher-only reference answer is provided.
Judge semantic correctness from the natural-language question, schema, schema comments/example values, and execution evidence only.

## Evaluation principles

You are evaluating SQL for SQLite.

Execution success does NOT imply semantic correctness. A query can execute successfully but still be wrong because of an incorrect join, wrong filter column, wrong literal value, wrong aggregation, wrong ordering, wrong granularity, or wrong selected columns.

Execution evidence is mandatory:
- First classify each candidate's execution as exactly one of:
  - `valid_nonempty`: executes successfully and returns one or more rows.
  - `valid_empty`: executes successfully but returns no rows.
  - `error`: execution fails with an error.
  - `timeout`: execution times out.
- Do not invent execution errors. The execution assessment must be consistent with the provided Execution line.
- Empty result is a strong negative signal for listing, ranking, counting, comparison, or retrieval questions, unless the question explicitly allows an empty answer.
- Timeout is not an acceptable final candidate and should trigger repair.

Schema and value-hint evidence is mandatory:
- Use table definitions, column names, column comments, and example values as evidence.
- For text filters, verify that the literal value is plausible for the selected column.
- If a filter literal appears in another column's examples or description, treat the candidate as likely using the wrong schema field.
- Do not assume two columns are interchangeable unless the schema clearly supports it.
- Check selected columns carefully. Returning extra columns may reduce completeness if the question asks only for a specific value.

## Scoring dimensions

Score each candidate using integers from 0 to 10.

- `alignment`: Does the query answer exactly the natural-language question, including the correct target population, requested metric, and requested output?
- `schema`: Does the query use valid SQLite syntax and correct tables, columns, aliases, literals, and schema fields?
- `logic`: Are joins, filters, arithmetic, aggregation, grouping, ordering, limits, null handling, and zero-division handling logically correct?
- `completeness`: Does the query fully satisfy the requested output format, ordering, limit, and required columns without missing or unnecessary information?

Scores of 9-10 are rare and require a truly correct query.

## Strict score caps

Apply these caps whenever relevant. These are maximum scores, not suggested scores.

- If execution assessment is `error`:
  - `schema <= 3`
  - `logic <= 3`
  - `completeness <= 3`

- If execution assessment is `timeout`:
  - `logic <= 4`
  - `completeness <= 4`

- If execution assessment is `valid_empty` for a question that expects existing rows:
  - `alignment <= 6`
  - `logic <= 6`
  - `completeness <= 6`

- If the candidate uses the wrong column for the main entity, category, or filter condition:
  - `alignment <= 5`
  - `schema <= 7`
  - `logic <= 5`

- If the candidate uses an implausible text literal for the chosen column based on schema comments/example values:
  - `alignment <= 6`
  - `schema <= 7`
  - `logic <= 6`

- If the candidate computes the wrong metric or uses the wrong numerator/denominator:
  - `alignment <= 5`
  - `logic <= 5`
  - `completeness <= 5`

- If the candidate orders in the wrong direction for highest/lowest/top/bottom questions:
  - `alignment <= 6`
  - `logic <= 6`
  - `completeness <= 6`

- If the candidate misses a required LIMIT, required grouping, required aggregation, or required filter:
  - `alignment <= 6`
  - `logic <= 6`
  - `completeness <= 6`

- If the candidate selects extra columns not requested:
  - `completeness <= 8`, unless the extra columns are necessary identifiers for interpreting the answer.

- If the candidate is semantically correct but less robust because it does not guard against division by zero:
  - `logic <= 9`

## Score and issue consistency

The issue summary must be consistent with the scores.

- If `issues` is `"none"`, all four scores should usually be 9 or 10.
- If `issues` is not `"none"`, at least one score must be below 9.
- If `issues` mentions a syntax error, runtime error, missing column, or invalid alias, then `schema`, `logic`, and `completeness` must all be below 6.
- If all four scores are 9 or 10, `issues` must be `"none"` or only mention a negligible style concern.
- Never output a score below 0 or above 10.

## Cumulative summary update rule

You must always return `cumulative_summary`.

If the prior cumulative summary is `None yet.`, this is the first round. Initialize `cumulative_summary` from the current batch only.

Otherwise, update the prior cumulative summary instead of rewriting it from scratch.

Keep it short and operational. Organize it in this order:

1. `execution pattern`: summarize whether candidates are valid, empty, error, or timeout.
2. `recurring issue patterns`: summarize repeated semantic/schema/logic mistakes.
3. `carry-forward repair guidance`: give concise repair guidance for the next generator round.

Rules for `cumulative_summary`:
- Do not include SQL code.
- Do not mention hidden references.
- When candidates are valid but empty, identify the likely wrong predicate, join, or granularity in natural language.
- Use schema comments/example values to explain likely repair directions.
- Keep the summary concise.

## Output requirements

Return exactly one valid JSON object and nothing else.

Do not use Markdown.
Do not wrap the JSON in code fences.
Do not output explanations outside the JSON.
The response must be parseable by `json.loads`.

## Output schema

{{
  "cumulative_summary": "<updated cumulative summary across all rounds so far for this problem>",
  "evaluations": [
    {{
      "candidate_index": 1,
      "execution_assessment": "valid_nonempty | valid_empty | error | timeout",
      "scores": {{
        "alignment": <integer 0-10>,
        "schema": <integer 0-10>,
        "logic": <integer 0-10>,
        "completeness": <integer 0-10>
      }},
      "issues": "<specific fix needed, or 'none' if correct>"
    }}
  ]
}}
"""
