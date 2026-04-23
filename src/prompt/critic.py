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
    "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY", "NONE"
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
    "NONE": "The query looks correct. No changes needed.",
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
1. Decompose the question into concrete requirements.
2. Check whether the candidate SQL satisfies each requirement.
3. Diagnose the main semantic discrepancy, if any.
4. Attribute the likely root causes to specific SQL clause families.
5. Recommend the next mutation target(s).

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
- If semantics are wrong, you must explain the discrepancy and root cause clearly.
- Only set `target` to `NONE` when the candidate is semantically correct.
- Scores of 9-10 are rare and require a truly correct query.
- Set `matches_reference_semantics` to `null` because no hidden reference is available.
- Set `used_reference_signal` to `false`.

## Mutation Targets (can select multiple)
{targets_list}

## Output
```json
{{
  "reasoning": "<step-by-step diagnosis>",
  "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
  "requirement_checklist": [
    {{"requirement": "<requirement>", "status": "met|partial|missing", "evidence": "<brief evidence>"}}
  ],
  "discrepancy_summary": "<semantic gap between question and candidate, or 'none'>",
  "root_causes": [
    {{"clause": "<SELECT|FROM|JOIN|WHERE|GROUP_BY|HAVING|ORDER_BY|LIMIT|AGGREGATION|DISTINCT|SUBQUERY>", "cause": "<brief natural-language cause>"}}
  ],
  "issues": "<specific fix needed, or 'none' if correct>",
  "matches_reference_semantics": null,
  "used_reference_signal": false,
  "target": ["<target1>", "<target2>"]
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
1. Decompose the question into concrete requirements.
2. Check whether the candidate SQL satisfies each requirement.
3. Diagnose the main semantic discrepancy, if any.
4. Attribute the likely root causes to specific SQL clause families.
5. Recommend the next mutation target(s).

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
- If semantics are wrong, you must explain the discrepancy and root cause clearly.
- Only set `target` to `NONE` when the candidate is semantically correct.
- Scores of 9-10 are rare and require a truly correct query.
- Set `matches_reference_semantics` based on the hidden teacher-only reference.
- Set `used_reference_signal` to `true` only if that hidden reference materially informed your diagnosis.

## Mutation Targets (can select multiple)
{targets_list}

## Output
```json
{{
  "reasoning": "<step-by-step diagnosis>",
  "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
  "requirement_checklist": [
    {{"requirement": "<requirement>", "status": "met|partial|missing", "evidence": "<brief evidence>"}}
  ],
  "discrepancy_summary": "<semantic gap between question and candidate, or 'none'>",
  "root_causes": [
    {{"clause": "<SELECT|FROM|JOIN|WHERE|GROUP_BY|HAVING|ORDER_BY|LIMIT|AGGREGATION|DISTINCT|SUBQUERY>", "cause": "<brief natural-language cause>"}}
  ],
  "issues": "<specific fix needed, or 'none' if correct>",
  "matches_reference_semantics": true,
  "used_reference_signal": false,
  "target": ["<target1>", "<target2>"]
}}
```
"""
