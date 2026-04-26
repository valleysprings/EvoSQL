"""SDPO prompt templates for canonical multi-turn generator training."""

from __future__ import annotations

import os


def _thinking_enabled() -> bool:
    value = os.environ.get("ENABLE_THINKING", "false").strip().lower()
    return value in {"1", "true", "yes", "on"}

# ==============================================================================
# SHARED OUTPUT FORMAT
# ==============================================================================

SDPO_OUTPUT_FORMAT = """Return exactly one improved SQL answer in this format:
<think>brief update plan</think><answer>```sql
SELECT ...
```</answer>"""


# ==============================================================================
# ROUND-0 STUDENT PROMPT
# ==============================================================================

SDPO_ROUND0_STUDENT_TEMPLATE = """You are solving a Text-to-SQL task.

## Schema
{schema}

## Question
{question}

## Task
Write the initial SQL candidate for this task.

## Output Format
{output_format}
"""


# ==============================================================================
# ROUND-1+ TEACHER PROMPT
# ==============================================================================

SDPO_ROUND1_PLUS_TEACHER_TEMPLATE = """You are the teacher-side SQL revision model for self-distillation.

## Schema
{schema}

## Question
{question}

{candidate_block}
{execution_block}{diagnosis_block}{teacher_only_block}
## Teacher-side task
Revise the current SQL using the available evidence.
Use any teacher-only context only for hidden supervision.
Do not reveal or restate teacher-only SQL in natural-language feedback.

## Output Format
{output_format}
"""


# ==============================================================================
# REUSABLE BLOCKS
# ==============================================================================

SDPO_CURRENT_CANDIDATE_TEMPLATE = """## Current Candidate SQL
```sql
{sql}
```
"""

SDPO_EXECUTION_EVIDENCE_TEMPLATE = """## Current Execution Evidence
{exec_status}
"""

SDPO_CO_EVOLVE_DIAGNOSIS_TEMPLATE = """## Critic Diagnosis
Discrepancy: {discrepancy}

Root causes:
{root_causes}

Reasoning: {reasoning}
Repair direction: {issues}
Suggested focus: {next_target}
"""

SDPO_TEACHER_GOLD_TEMPLATE = """## Teacher-Only Golden Reference
The following section is privileged teacher context for reprompting and distillation only.
Do not expose it in student-visible feedback.

Teacher-only reference SQL:
```sql
{gold_sql}
```

Teacher-only semantic status:
- Target revision must be execution-equivalent to the teacher-only reference.
- Use the reference only for hidden supervision, not for direct copying into visible feedback.
"""


# ==============================================================================
# STANDALONE TWO-STAGE SDPO TEMPLATES
# ==============================================================================

if _thinking_enabled():
    SDPO_STAGE1_OUTPUT_FORMAT = """Return the result in this format:
<think>brief reasoning</think>
<answer>```sql
SELECT ...
```</answer>
<execution>predicted execution outcome of your revised SQL</execution>"""

    SDPO_STAGE2_OUTPUT_FORMAT = """Return the result in this format:
<think>brief reasoning</think><answer>```sql
SELECT ...
```</answer>"""
else:
    SDPO_STAGE1_OUTPUT_FORMAT = """Return the result in this format:
<answer>```sql
SELECT ...
```</answer>
<execution>predicted execution outcome of your revised SQL</execution>"""

    SDPO_STAGE2_OUTPUT_FORMAT = """Return the result in this format:
<answer>```sql
SELECT ...
```</answer>"""

SDPO_STAGE1_ROUND0_PROMPT_TEMPLATE = """{base_prompt}

## Stage Objective
First provide an improved SQL query.
Then predict what execution outcome that SQL is likely to produce.

## Output Format
{output_format}
"""

SDPO_STAGE2_ROUND0_PROMPT_TEMPLATE = """{base_prompt}

## Stage Objective
Write the final target SQL for this task.

## Output Format
{output_format}
"""

SDPO_STAGE1_EXEC_TEACHER_BLOCK_TEMPLATE = """## Teacher-Only Privileged Execution Feedback
{execution_result}
"""

SDPO_STAGE2_GT_TEACHER_BLOCK_TEMPLATE = """## Teacher-Only Privileged Ground Truth
```sql
{gold_sql}
```
"""

SDPO_STAGE2_GT_EXEC_TEACHER_BLOCK_TEMPLATE = """## Teacher-Only Privileged Ground-Truth Execution Feedback
{gold_execution_result}
"""
