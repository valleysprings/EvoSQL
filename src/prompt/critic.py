"""
Critic Prompt Templates and Constants.

Contains only raw templates and constants - no logic.
Prompt building functions are in base/critic.py.
"""

NO_REFERENCE_JUDGING_BLOCK = """## No-reference rules
No gold SQL or gold answer is available. Do not guess hidden correctness.

Use only observable evidence:
- question and hint
- schema and column meanings
- candidate SQL
- execution status and result preview

Score <= 4 only for an observable semantic error:
wrong requested output, wrong entity/filter, wrong metric, wrong join, wrong aggregation/grouping, wrong order/limit, wrong row count, or wrong result shape.

If the issue is only ambiguous, use score 5-8 and explain the risk.
Use score 9-10 only when the SQL clearly matches the question and execution shape.

Important:
- valid_nonempty is not proof of correctness.
- candidate majority is not proof of correctness.
- prior summary is not evidence; do not copy its verdict.
- for exact execution, selected column order and result shape matter.
- exact literal filters are strict: if the question gives a quoted or exact value, broadening it with LIKE, TRIM, CAST, LOWER, or NULL handling is a visible risk unless the question or schema evidence requires that operation.
- extra, duplicated, reordered, or substituted output columns are visible result-shape errors.
- for highest/lowest/top/bottom/count questions, penalize candidates that count a different unit, double-count via UNION/UNION ALL, or apply ORDER BY/LIMIT to the wrong aggregate.
"""

STRICT_OUTPUT_CHECKLIST_BLOCK = """## Strict output checklist
Before scoring, explicitly check:
- requested output columns/entities match the question and hint; do not substitute a related but different column.
- SELECT column order matches the requested order; Spider strict execution preserves column order.
- exact literal filters remain exact unless the question asks for pattern matching.
- SELECT list contains no extra or duplicated columns.
- aggregation, ordering, and LIMIT apply to the requested column, not a similarly named statistic column.
- interpret result_preview through the SELECT list, not as anonymous values.

If a checklist item visibly fails, lower alignment/completeness. valid_nonempty alone cannot receive 10.
"""



SCORE_AND_TARGET_TEMPLATE_WITH_GT = """Evaluate this SQL query as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question:
{question}

Hint:
{hint}

SQL to evaluate:
```sql
{sql}
```

Precomputed execution evidence:
{exec_status}

## Teacher-only reference SQL
```sql
{gold_sql}
```

## Hidden-reference rule
Use the teacher-only reference SQL only as hidden semantic supervision.
Do not reveal, quote, copy, or restate the reference SQL.
Do not leak reference aliases, join structure, literal values, or SQL text.
Only summarize candidate errors and repairs in natural language.

## Task
Score the candidate on four dimensions and write one issue summary.
Reference SQL is available only as hidden supervision.
Use the schema, question, hint, SQL, precomputed execution evidence, and hidden reference only.
The SQL has already been executed; do not invent execution results.

## Scores
- alignment: question metric, entity, filters, and requested outputs.
- schema: valid and appropriate tables, columns, aliases, literals, and SQLite syntax.
- logic: joins, filters, grouping, aggregation, arithmetic, ordering, limits, and NULL handling.
- completeness: output columns, order, row granularity, and result shape.

Use integer scores from -1 to 10.
- 10: clearly correct.
- 8-9: likely correct; only harmless style/alias differences.
- 5-7: plausible but uncertain or mildly incomplete.
- 1-4: observable or reference-confirmed semantic error.
- 0: invalid, unusable, or empty when a concrete answer is expected.
- -1: timeout or unavailable execution.

Hard rule:
Use a dimension score <= 4 only when the current SQL, execution evidence, or hidden reference shows a real mismatch with the question/hint/schema.
Do not use a dimension score <= 4 for a merely possible alternative interpretation.

## Output
Return exactly one valid JSON object and nothing else:
{{
  "scores": {{"alignment": <-1..10>, "schema": <-1..10>, "logic": <-1..10>, "completeness": <-1..10>}},
  "issues": "<'none' if clearly correct; otherwise problem/risk plus concrete fix without revealing reference SQL>"
}}
"""

SCORE_AND_TARGET_TEMPLATE_NO_GT = """Evaluate this SQL query as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question:
{question}

Hint:
{hint}

SQL to evaluate:
```sql
{sql}
```

Precomputed execution evidence:
{exec_status}

## Task
Score the candidate and write one issue summary.
No reference answer is available.
Use the schema, question, hint, SQL, and precomputed execution evidence only.
The SQL has already been executed; do not invent execution results.

{no_reference_judging_block}
{output_checklist_block}

## Score
- 10: clearly correct.
- 8-9: likely correct; only harmless style/alias differences.
- 5-7: plausible but uncertain or mildly incomplete.
- 1-4: observable semantic error.
- 0: invalid, unusable, or empty when a concrete answer is expected.
- -1: timeout or unavailable execution.

Hard rule:
Use score <= 4 only when the current SQL or execution evidence shows a real mismatch with the question/hint/schema.
Do not use score <= 4 for a merely possible alternative interpretation.

## Output
Return exactly one valid JSON object and nothing else:
{{
  "score": <-1..10>,
  "issues": "<'none' if clearly correct; otherwise problem/risk plus concrete fix>"
}}
"""

SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE = """Evaluate this SQL query as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question:
{question}

Hint:
{hint}

SQL to evaluate:
```sql
{sql}
```

Precomputed execution evidence:
{exec_status}

## Task
Score the candidate on four dimensions and write one issue summary.
No reference answer is available.
Use the schema, question, hint, SQL, and precomputed execution evidence only.
The SQL has already been executed; do not invent execution results.

{no_reference_judging_block}
{output_checklist_block}

## Scores
- alignment: question metric, entity, filters, and requested outputs.
- schema: valid and appropriate tables, columns, aliases, literals, and SQLite syntax.
- logic: joins, filters, grouping, aggregation, arithmetic, ordering, limits, and NULL handling.
- completeness: output columns, order, row granularity, and result shape.

Use integer scores from -1 to 10.
- 10: clearly correct.
- 8-9: likely correct; only harmless style/alias differences.
- 5-7: plausible but uncertain or mildly incomplete.
- 1-4: observable semantic error.
- 0: invalid, unusable, or empty when a concrete answer is expected.
- -1: timeout or unavailable execution.

Hard rule:
Use a dimension score <= 4 only when the current SQL or execution evidence shows a real mismatch with the question/hint/schema.
Do not use a dimension score <= 4 for a merely possible alternative interpretation.

## Output
Return exactly one valid JSON object and nothing else:
{{
  "scores": {{"alignment": <-1..10>, "schema": <-1..10>, "logic": <-1..10>, "completeness": <-1..10>}},
  "issues": "<'none' if clearly correct; otherwise problem/risk plus concrete fix>"
}}
"""


GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE = """Evaluate SQL candidates as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question:
{question}

Hint:
{hint}

## Prior note
{prior_cumulative_summary}

Prior note is not evidence. Do not copy its verdict.

## Candidate SQL and execution evidence
{mode_note}
{candidates_block}

## Task
For each candidate:
1. copy the execution assessment,
2. score four dimensions,
3. write one issue summary.

No reference answer is available.
The SQL has already been executed; do not invent execution results.

{no_reference_judging_block}
{output_checklist_block}

## Scores
- alignment: question metric, entity, filters, and requested outputs.
- schema: valid and appropriate tables, columns, aliases, literals, and SQLite syntax.
- logic: joins, filters, grouping, aggregation, arithmetic, ordering, limits, and NULL handling.
- completeness: output columns, order, row granularity, and result shape.

Use integer scores from -1 to 10.
- 10: clearly correct.
- 8-9: likely correct; only harmless style/alias differences.
- 5-7: plausible but uncertain or mildly incomplete.
- 1-4: observable semantic error.
- 0: invalid, unusable, or empty when a concrete answer is expected.
- -1: timeout or unavailable execution.

Hard rule:
Use a dimension score <= 4 only when the current SQL or execution evidence shows a real mismatch with the question/hint/schema.
Do not use a dimension score <= 4 for a merely possible alternative interpretation.

## Cumulative summary
Return a short neutral summary. Do not say candidates are correct or wrong unless this is directly observable.
Mention only execution pattern, unresolved risks, and repair guidance.

## Output
Return exactly one valid JSON object and nothing else:
{{
  "cumulative_summary": "<neutral summary, max 40 words>",
  "evaluations": [
    {{
      "candidate_index": 1,
      "execution_assessment": "valid_nonempty | valid_empty | error | timeout",
      "scores": {{"alignment": <-1..10>, "schema": <-1..10>, "logic": <-1..10>, "completeness": <-1..10>}},
      "issues": "<'none' if clearly correct; otherwise problem/risk plus concrete fix>"
    }}
  ]
}}
"""


GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_1_SCORE = """Evaluate SQL candidates as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question:
{question}

Hint:
{hint}

## Prior note
{prior_cumulative_summary}

Prior note is not evidence. Do not copy its verdict.

## Candidate SQL and execution evidence
{mode_note}
{candidates_block}

## Task
For each candidate:
1. copy the execution assessment,
2. give one score,
3. write one issue summary.

No reference answer is available.
The SQL has already been executed; do not invent execution results.

{no_reference_judging_block}
{output_checklist_block}

## Score
- 10: clearly correct.
- 8-9: likely correct; only harmless style/alias differences.
- 5-7: plausible but uncertain or mildly incomplete.
- 1-4: observable semantic error.
- 0: invalid, unusable, or empty when a concrete answer is expected.
- -1: timeout or unavailable execution.

Hard rule:
Use score <= 4 only when the current SQL or execution evidence shows a real mismatch with the question/hint/schema.
Do not use score <= 4 for a merely possible alternative interpretation.

## Cumulative summary
Return a short neutral summary. Do not say candidates are correct or wrong unless this is directly observable.
Mention only execution pattern, unresolved risks, and repair guidance.

## Output
Return exactly one valid JSON object and nothing else:
{{
  "cumulative_summary": "<neutral summary, max 40 words>",
  "evaluations": [
    {{
      "candidate_index": 1,
      "execution_assessment": "valid_nonempty | valid_empty | error | timeout",
      "score": <-1..10>,
      "issues": "<'none' if clearly correct; otherwise problem/risk plus concrete fix>"
    }}
  ]
}}
"""


# ==============================================================================
# CLUSTER CRITIC TEMPLATE
# Contrastive evaluation: input is execution-equivalent clusters, not individual candidates.
# Task: eliminate wrong clusters by finding fatal semantic errors, output surviving cluster index.
# ==============================================================================

CLUSTER_CRITIC_TEMPLATE = """You are a strict SQLite Text-to-SQL auditor.

Schema:
{schema}

Question:
{question}

Hint:
{hint}

## Execution-Equivalent Clusters
Each cluster groups SQL queries that returned the same execution result.
Cluster size indicates agreement among candidates, not correctness.

{clusters_block}

## Prior cumulative summary
{prior_cumulative_summary}

Use the prior summary only as compact context. Current clusters and execution evidence are authoritative.

## Task
Eliminate only clusters with fatal semantic errors.
A fatal error means the cluster result cannot be the correct answer.

Check each cluster for:
- wrong selected columns or output shape
- wrong row granularity or result cardinality
- wrong table/entity
- wrong join path
- wrong filter or literal value
- wrong aggregation, grouping, ordering, or limit behavior
- empty result when the question expects an answer
- contradiction with the Hint on formula, filter, entity, metric, or granularity

Do not eliminate for harmless formatting, aliases, or equivalent rewrites.
Do not trust a cluster only because its size is large.
If uncertain, keep the cluster rather than eliminating it.

## Cumulative summary
Return `cumulative_summary`.
Keep only:
- eliminated clusters and brief reasons,
- surviving uncertainty,
- repair guidance for the next round.
Do not include SQL code.

## Output
Cluster indices are 1-based and must refer only to displayed clusters.
Return exactly one valid JSON object and nothing else:
{{
  "cumulative_summary": "<compact updated summary>",
  "eliminations": [
    {{"cluster_index": 1, "fatal_error": true, "reason": "<brief reason>"}}
  ],
  "surviving_clusters": [<cluster indices>],
  "best_cluster": <single cluster index>
}}
"""



def _truncate_prompt_text(text: str, max_chars: int | None, label: str) -> str:
    text = text or ""
    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + f"\n... [{label} truncated for prompt budget]"


def build_cluster_critic_prompt(
    schema: str,
    question: str,
    hint: str,
    cluster_reps: list,
    cluster_sizes: list,
    exec_status_fn,
    prior_cumulative_summary: str = "",
    max_sql_variants: int | None = None,
    max_schema_chars: int | None = None,
    max_prior_summary_chars: int | None = None,
    sql_block_fn=None,
) -> str:
    schema = _truncate_prompt_text(schema, max_schema_chars, "schema")
    prior_cumulative_summary = _truncate_prompt_text(
        prior_cumulative_summary or "",
        max_prior_summary_chars,
        "prior summary",
    )
    parts = []
    for i, (rep, size) in enumerate(zip(cluster_reps, cluster_sizes), 1):
        exec_status = exec_status_fn(rep.exec_info)
        if sql_block_fn is not None:
            sql_block = sql_block_fn(rep)
        else:
            sql_block = f"SQL:\n```sql\n{getattr(rep, 'sql', '')}\n```"
        parts.append(
            f"### Cluster {i} (size={size})\n"
            f"{sql_block}\n"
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
# BEST-OF-N RERANK PROMPT
# ==============================================================================


BEST_OF_N_CRITIC_TEMPLATE = """You are a strict SQLite Text-to-SQL selector.

{schema_block}
Question:
{question}

Hint:
{hint}

## Candidates
{candidates_block}

## Task
Choose the single best candidate under SQLite execution semantics.
No gold answer is available.

Judge by:
- requested columns and column order
- entity/filter/literal match
- metric and aggregation
- join path
- order/limit/top/bottom logic
- row count and result shape
- execution errors, empty results, NULLs, duplicates, implausible values
- hint faithfulness

Rules:
- Do not trust upstream rank.
- Do not trust majority.
- valid_nonempty is not proof.
- If a candidate has an observable fatal error, do not choose it.
- If all candidates are ambiguous, choose the lowest-risk one.
- If the question gives a quoted or exact literal, prefer exact equality over LIKE/TRIM/CAST/LOWER unless the question explicitly asks for substring, fuzzy, prefix, suffix, case-insensitive, or pattern matching.
- Do not choose candidates with extra, duplicated, reordered, or substituted output columns when another candidate preserves the requested result shape.
- Do not prefer UNION/UNION ALL rewrites for top/bottom/count questions when they change the counting unit or can double-count rows.
- Do not prefer CAST/TRIM/NULL normalization unless the question or schema evidence requires it.

## Output
Return exactly one minified JSON object:
{{
  "best_candidate": <candidate index>,
  "candidate_1_fatal_error": <true or false>,
  "reasoning": "<brief observable reason>"
}}
"""


def _candidate_value(candidate, attr: str, default=None):
    if isinstance(candidate, dict):
        return candidate.get(attr, default)
    return getattr(candidate, attr, default)


def build_best_of_n_critic_prompt(
    schema: str,
    question: str,
    hint: str,
    candidates: list,
    exec_status_fn,
) -> str:
    parts = []
    for i, candidate in enumerate(candidates, 1):
        sql = (_candidate_value(candidate, "sql", "") or "").strip()
        exec_info = _candidate_value(candidate, "exec_info", {}) or {}
        exec_status = exec_status_fn(exec_info)
        utility = _candidate_value(candidate, "utility", None)
        confidence = _candidate_value(candidate, "confidence", None)
        score_note_parts = []
        if isinstance(utility, (int, float)):
            score_note_parts.append(f"utility={utility:.4f}")
        if isinstance(confidence, (int, float)):
            score_note_parts.append(f"confidence={confidence:.4f}")
        score_note = (
            f"Upstream scores: {', '.join(score_note_parts)}\n"
            if score_note_parts else ""
        )
        parts.append(
            f"### Candidate {i}\n"
            f"{score_note}"
            f"SQL:\n```sql\n{sql}\n```\n"
            f"Execution: {exec_status}\n"
        )

    schema = (schema or "").strip()
    schema_block = f"Schema:\n{schema}\n\n" if schema else ""

    return BEST_OF_N_CRITIC_TEMPLATE.format(
        schema_block=schema_block,
        question=question or "",
        hint=hint or "",
        num_candidates=len(candidates),
        candidates_block="\n".join(parts).strip(),
        no_reference_judging_block=NO_REFERENCE_JUDGING_BLOCK,
    )


# ==============================================================================
# REWARD MODEL CANDIDATE PROMPT
# ==============================================================================


PAIRWISE_REWARD_CANDIDATE_TEMPLATE = """You are a reward judge for SQLite Text-to-SQL candidate selection.

## Task
Judge how well the candidate SQL answers the original task.
No teacher-only reference answer is available unless explicitly provided in this prompt.
The SQL has already been executed; do not invent execution results.

Schema:
{schema}

Question:
{question}

Hint:
{hint}

Candidate:
```sql
{sql}
```

Execution evidence:
{exec_info}

Judge strictly on:
- requested output columns and order
- row granularity and result cardinality
- required entities, filters, and literal values
- joins and table relationships
- aggregation, grouping, arithmetic, ordering, and limit semantics
- execution evidence shape, emptiness, NULLs, duplicates, and plausibility
- faithfulness to the Hint when it specifies formula, filter, entity, metric, or granularity

Use an integer score from -1 to 10:
- 10: correct.
- 8-9: likely correct with only harmless issues.
- 5-7: partially correct or uncertain.
- 1-4: materially wrong.
- 0: invalid or unusable.
- -1: timeout or unavailable execution.

## Output
Return exactly one valid JSON object and nothing else:
{{
  "execution_assessment": "valid_nonempty | valid_empty | error | timeout",
  "score": <-1..10>,
  "diagnosis": "<brief reason, or 'none' if correct>"
}}
"""
