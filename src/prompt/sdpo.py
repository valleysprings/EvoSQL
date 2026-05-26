"""SDPO prompt templates for bidirectional Text-to-SQL training."""

from __future__ import annotations


DEDUCTION_PROMPT_TEMPLATE = f"""Schema:
{{schema}}

Question:
{{question}}

Hint:
{{hint}}

## Gold SQL Query
```sql
{{sql}}
```

## Direction
Deduction: gold SQL query -> execution result.

## Task
Predict the execution result of the gold SQL query.

The execution result should be the actual query output represented as structured JSON. Preserve row order and column order.
If the result is long, still output the execution result rather than a prose summary.

## Output Format
Think briefly, then end with exactly one valid JSON object:
{{{{
  "execution_result": {{{{
    "status": "EXEC_OK",
    "row_count": 1,
    "rows": [["value"]]
  }}}}
}}}}
"""


INDUCTION_PROMPT_TEMPLATE = f"""Schema:
{{schema}}

Question:
{{question}}

Hint:
{{hint}}

## Execution Result
{{execution_result}}

## Direction
Induction: execution result -> SQL query.

## Task
Write the SQL query for the task using the Schema, Question, Hint, and execution result.

The execution result is conditioning evidence. It may help determine output shape, row cardinality, aggregation, ordering, limits, and key values, but it does not override the Schema, Question, or Hint.

Before writing the SQL, ensure that the query:
- uses only schema-defined tables and columns;
- returns only the requested columns, in the requested order;
- matches the requested row granularity and result cardinality;
- uses filters, joins, aggregation, grouping, ordering, HAVING, and LIMIT only when supported by the task;
- preserves the numeric scale implied by the Schema, Question, Hint, and execution result;
- avoids SELECT *, unnecessary DISTINCT, and unsupported calculations.

## Output Format
Think briefly, then end with exactly one valid JSON object:
{{{{
  "sql": "SELECT ..."
}}}}
"""


DEDUCTION_TEACHER_BLOCK_TEMPLATE = """## Teacher-Only Privileged Gold Execution Result
{execution_result}
"""


INDUCTION_TEACHER_BLOCK_TEMPLATE = """## Teacher-Only Privileged Gold SQL
```sql
{gold_sql}
```
"""
