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


GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT = """Evaluate a batch of SQL candidates as a strict SQL teacher.

{question}

## Prior cumulative summary
{prior_cumulative_summary}

## Candidates
{candidates_block}

## Reference availability
No teacher-only reference answer is provided.
Judge semantic correctness from the question and execution evidence only.

## Task
For each candidate:
1. Score the candidate on the four dimensions below.
2. Write a concise issue summary describing what is wrong.

Important:
- Execution success does NOT imply semantic correctness.
- Empty result is a strong negative signal and usually indicates wrong filters, joins, or granularity.
- Timeout is not an acceptable final candidate and should trigger repair.
- Scores of 9-10 are rare and require a truly correct query.

## Cumulative summary update rule
- You must always return `cumulative_summary`.
- If the prior cumulative summary is `None yet.`, this is the first round. Initialize `cumulative_summary` from the current batch only.
- Otherwise, update the prior cumulative summary instead of rewriting it from scratch.
- Keep it short and operational. Organize it in this order:
  1. execution pattern
  2. recurring issue patterns
  3. carry-forward repair guidance for the next generator round
- Do not include SQL code. Do not mention hidden references. Do not output extra sections outside the JSON.

## Output
```json
{{
  "cumulative_summary": "<updated cumulative summary across all rounds so far for this problem>",
  "evaluations": [
    {{
      "candidate_index": 1,
      "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
      "issues": "<specific fix needed, or 'none' if correct>"
    }}
  ]
}}
```
"""
