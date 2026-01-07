"""
Lineage-Evolve Adaptive Prompts - Critic-guided group strategy with experience accumulation.

Prompts:
1. pre_evaluate_groups - Critic decides which groups generate auxiliary SQL
2. generate_auxiliary_sql - Generate verification/exploration SQLs
3. score_candidates_and_experience - Score both candidates and experience
4. aggregated_mutation_adaptive - Combine candidates + experience for mutation
"""

from utils.parser.llm import get_exec_status_string


# ==============================================================================
# PRE-EVALUATE GROUPS PROMPT
# ==============================================================================
PRE_EVALUATE_GROUPS_TEMPLATE = """You are a SQL task analyzer.

## Task
Analyze the question and decide:
1. Problem difficulty (easy/medium/hard)
2. How many groups (out of {num_groups}) should generate auxiliary SQL
3. What type of auxiliary SQL is needed

## Database Schema
{schema}

## Question
{question}

## Difficulty Criteria
- **Easy**: Single table, simple filter -> 0 auxiliary groups
- **Medium**: 2-3 tables, joins -> 0-1 auxiliary groups
- **Hard**: Multi-hop, ambiguous values, complex joins -> 1-{max_auxiliary} auxiliary groups

## Auxiliary Types
- **value_check**: Verify specific values exist
- **count_check**: Count rows to validate assumptions
- **schema_explore**: Explore table relationships
- **result_verify**: Check intermediate results

## Output Format
```json
{{
  "difficulty": "easy|medium|hard",
  "num_auxiliary_groups": 0|1|2,
  "auxiliary_type": "value_check|count_check|schema_explore|result_verify",
  "suggestions": ["what to check 1", "what to check 2"]
}}
```
"""


def pre_evaluate_groups(
    schema: str,
    question: str,
    num_groups: int,
    max_auxiliary: int = 2,
) -> str:
    """Build prompt for pre-evaluation to decide group strategies."""
    return PRE_EVALUATE_GROUPS_TEMPLATE.format(
        schema=schema,
        question=question,
        num_groups=num_groups,
        max_auxiliary=max_auxiliary,
    )


# ==============================================================================
# AUXILIARY SQL GENERATION PROMPT
# ==============================================================================
AUXILIARY_SQL_TEMPLATE = """You are a SQL expert. Generate auxiliary SQLs for verification.

## Database Schema
{schema}

## Question
{question}

## Auxiliary Type: {aux_type}
{aux_type_description}

## What to Check
{suggestions}

## Task
Generate {num_auxiliary} simple auxiliary SQLs. Each should:
- Be simple (prefer single table)
- Check ONE specific thing
- Help answer the main question

## Output Format
```json
{{
  "auxiliary_sqls": [
    {{"purpose": "{aux_type}", "description": "what it checks", "sql": "SELECT ..."}},
    ...
  ]
}}
```
"""

AUX_TYPE_DESCRIPTIONS = {
    'value_check': 'Verify if specific values exist in columns',
    'count_check': 'Count rows to validate assumptions about data',
    'schema_explore': 'Explore table relationships and column contents',
    'result_verify': 'Check intermediate results for multi-step queries',
}


def generate_auxiliary_sql(
    schema: str,
    question: str,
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
        aux_type=aux_type,
        aux_type_description=aux_type_desc,
        suggestions=suggestions_str,
        num_auxiliary=num_auxiliary,
    )


# ==============================================================================
# SCORE CANDIDATES AND EXPERIENCE PROMPT
# ==============================================================================
SCORE_ALL_TEMPLATE = """You are a SQL quality evaluator.

## Task
Score ALL candidate SQLs and experience entries.

## Database Schema
{schema}

## Question
{question}

## Candidates to Evaluate
{candidates_section}

## Experience to Evaluate
{experience_section}

## Scoring Rubrics

### For Candidates (0-10 each)
| Score | Syntax | Schema | Logic | Completeness |
|-------|--------|--------|-------|--------------|
| 10 | Perfect | Perfect match | Exactly right | Complete answer |
| 7-9 | Minor issues | Suboptimal | Mostly correct | Mostly complete |
| 4-6 | Runs w/issues | Wrong names | Partially correct | Missing parts |
| 1-3 | Syntax error | Major errors | Fundamentally wrong | Incomplete |

### For Experience (0-10)
| Score | Usefulness |
|-------|------------|
| 10 | Critical insight for solving |
| 7-9 | Very helpful information |
| 4-6 | Somewhat useful |
| 1-3 | Not helpful |

## Output Format
```json
{{
  "candidate_scores": [
    {{"id": 1, "syntax": 8, "schema": 7, "logic": 6, "completeness": 7, "issues": "...", "target": "WHERE"}},
    ...
  ],
  "experience_scores": [
    {{"id": 1, "usefulness": 8, "reason": "why useful"}},
    ...
  ]
}}
```
"""


def score_candidates_and_experience(
    schema: str,
    question: str,
    candidates: list,
    experience: list,
) -> str:
    """Build prompt for scoring both candidates and experience."""
    # Build candidates section
    candidates_section = ""
    for i, cand in enumerate(candidates, 1):
        sql = cand.get('sql', '')
        exec_info = cand.get('exec_info', {})
        exec_status = get_exec_status_string(exec_info)
        candidates_section += f"### Candidate {i}\n```sql\n{sql}\n```\nExecution: {exec_status}\n\n"

    if not candidates_section:
        candidates_section = "No candidates to evaluate.\n"

    # Build experience section
    experience_section = ""
    for i, exp in enumerate(experience, 1):
        purpose = exp.get('purpose', 'check')
        desc = exp.get('description', '')
        sql = exp.get('sql', '')
        result = exp.get('result', 'N/A')
        error = exp.get('error')

        # Format result compactly
        if error:
            result_str = f"Error: {error[:100]}"
        elif isinstance(result, list):
            if len(result) == 0:
                result_str = "Empty (0 rows)"
            elif len(result) == 1 and len(result[0]) == 1:
                result_str = str(result[0][0])
            elif len(result) <= 3:
                result_str = str(result)
            else:
                result_str = f"{result[:3]}... ({len(result)} rows)"
        else:
            result_str = str(result)

        experience_section += f"### Experience {i} [{purpose}]\n"
        if desc:
            experience_section += f"Description: {desc}\n"
        experience_section += f"```sql\n{sql}\n```\nResult: {result_str}\n\n"

    if not experience_section:
        experience_section = "No experience to evaluate.\n"

    return SCORE_ALL_TEMPLATE.format(
        schema=schema,
        question=question,
        candidates_section=candidates_section.strip(),
        experience_section=experience_section.strip(),
    )


# ==============================================================================
# DECIDE NEXT ROUND STRATEGY PROMPT
# ==============================================================================
DECIDE_NEXT_ROUND_TEMPLATE = """You are a SQL task strategist.

## Task
Based on current candidates and experience, decide next round's generation strategy.

## Database Schema
{schema}

## Question
{question}

## Current Candidates Summary
{candidates_summary}

## Accumulated Experience
{experience_summary}

## Decision Criteria
- If candidates are mostly correct (high scores) -> fewer auxiliary groups (0-1)
- If candidates have errors or low scores -> more auxiliary groups (1-2)
- If experience is insufficient -> prioritize schema_explore or value_check
- If logic errors dominate -> prioritize result_verify

## Auxiliary Types
- **value_check**: Verify specific values exist
- **count_check**: Count rows to validate assumptions
- **schema_explore**: Explore table relationships
- **result_verify**: Check intermediate results

## Output Format
```json
{{
  "analysis": "brief analysis of current state",
  "num_auxiliary_groups": 0|1|2,
  "auxiliary_type": "value_check|count_check|schema_explore|result_verify",
  "suggestions": ["what to check 1", "what to check 2"]
}}
```
"""


def decide_next_round_strategy(
    schema: str,
    question: str,
    candidates: list,
    experience: list,
    num_groups: int,
    max_auxiliary: int = 2,
) -> str:
    """
    Build prompt for deciding next round's generation strategy.

    Args:
        schema: Database schema
        question: Original question
        candidates: Current candidates with scores
        experience: Accumulated experience
        num_groups: Total number of groups
        max_auxiliary: Maximum auxiliary groups allowed

    Returns:
        Formatted prompt string
    """
    # Build candidates summary
    if candidates:
        scored = [c for c in candidates if 'confidence' in c]
        if scored:
            avg_score = sum(c['confidence'] for c in scored) / len(scored)
            high_score = sum(1 for c in scored if c['confidence'] >= 7)
            low_score = sum(1 for c in scored if c['confidence'] < 5)
            candidates_summary = f"Total: {len(candidates)}, Scored: {len(scored)}, Avg: {avg_score:.1f}/10\n"
            candidates_summary += f"High (>=7): {high_score}, Low (<5): {low_score}\n"
            # Top issues
            issues = [c.get('issues', '') for c in scored if c.get('issues')][:3]
            if issues:
                candidates_summary += "Common issues: " + "; ".join(issues)
        else:
            candidates_summary = f"Total: {len(candidates)}, No scores yet"
    else:
        candidates_summary = "No candidates yet"

    # Build experience summary
    if experience:
        exp_summary = f"Total: {len(experience)} entries\n"
        for i, exp in enumerate(experience[:5], 1):
            purpose = exp.get('purpose', 'check')
            result = exp.get('result', 'N/A')
            score = exp.get('score')
            if isinstance(result, list):
                result_str = f"{len(result)} rows" if result else "Empty"
            else:
                result_str = str(result)[:50]
            score_str = f" (score: {score})" if score else ""
            exp_summary += f"  {i}. [{purpose}]{score_str}: {result_str}\n"
    else:
        exp_summary = "No experience yet"

    return DECIDE_NEXT_ROUND_TEMPLATE.format(
        schema=schema,
        question=question,
        candidates_summary=candidates_summary,
        experience_summary=exp_summary,
    )


# ==============================================================================
# AGGREGATED MUTATION PROMPT WITH EXPERIENCE
# ==============================================================================
AGGREGATED_MUTATION_ADAPTIVE_TEMPLATE = """{question}

## Accumulated Experience (Auxiliary SQL Results)
{experience_section}

## {num_candidates} Candidates with Scores:
{candidates_section}

Based on the experience above and candidate analysis, generate the best SQL.
Output A SINGLE SQL in ```sql``` tags:

```sql
SELECT column FROM table WHERE condition;
```
"""


def aggregated_mutation_adaptive(
    question: str,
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

    # Build candidates section
    candidates_section = ""
    for i, cand in enumerate(candidates, 1):
        sql = cand.get('sql', '')
        conf = cand.get('confidence', 0)
        issues = cand.get('issues', '')
        exec_info = cand.get('exec_info', {})
        exec_status = get_exec_status_string(exec_info)

        candidates_section += f"""### Candidate {i} (score: {conf:.1f}/10)
```sql
{sql}
```
Execution: {exec_status}
"""
        if issues:
            candidates_section += f"Issues: {issues}\n"
        candidates_section += "\n"

    return AGGREGATED_MUTATION_ADAPTIVE_TEMPLATE.format(
        question=question,
        experience_section=experience_section,
        num_candidates=len(candidates),
        candidates_section=candidates_section.strip(),
    )
