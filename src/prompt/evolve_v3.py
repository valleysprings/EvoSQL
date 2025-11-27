"""
Self-Evolve V3 prompts: Skeleton-Constrained Mutation with Confidence Verifier

Prompts for:
1. Elicit (first round) - generate SQL with decomposition
2. Mutation - skeleton-constrained SQL improvement
3. Verifier - confidence scoring without gold answer leakage
"""

import re
from typing import Dict, Any


# ==============================================================================
# ELICIT PROMPT (First Round) - Generate SQL with decomposition
# ==============================================================================

ELICIT_PROMPT_V3 = """You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question.

{question}

Instructions:
1. First, decompose the question into logical steps:
   - What information is being asked?
   - Which tables contain this information?
   - How are the tables related?
   - What filters/conditions are needed?
   - What aggregations/ordering are needed?

2. Then write the SQL query following this structure.

3. Make sure you only output the information that is asked in the question.

Output Format:
<think>
[Your step-by-step decomposition here]
</think>

<answer>
```sql
-- Your SQL query
```
</answer>

Take a deep breath and think step by step."""


# ==============================================================================
# MUTATION PROMPT - Skeleton-constrained SQL improvement
# ==============================================================================

MUTATION_PROMPT_V3 = """You are a SQL expert. You are given:
1. A database schema and natural language question
2. A SQL skeleton (structural template that MUST be preserved)
3. A base SQL query
4. A specific mutation target

Your task: Improve the SQL by modifying ONLY the {mutation_target} part while keeping the skeleton structure intact.

{question}

SQL Skeleton (MUST preserve this structure):
{skeleton}

Base SQL Query:
```sql
{base_sql}
```
Execution Status: {exec_status}

Mutation Target: {mutation_target}
{mutation_instructions}

Important:
- You MUST keep the overall skeleton structure (the same clauses in the same order)
- Only modify the specified target area
- Do NOT add or remove major clauses (SELECT, FROM, JOIN, WHERE, etc.)

Output your improved SQL:
```sql
-- Your improved SQL query
```
"""

MUTATION_INSTRUCTIONS = {
    "SELECT": "Focus on: column selection, aliases, DISTINCT, aggregation functions (COUNT, SUM, AVG, MAX, MIN)",
    "FROM_JOIN": "Focus on: table aliases, join types (INNER/LEFT/RIGHT), join conditions",
    "WHERE": "Focus on: filter conditions, comparisons, IN/NOT IN, LIKE, NULL checks, subquery conditions",
    "GROUP_ORDER": "Focus on: GROUP BY columns, HAVING conditions, ORDER BY columns and direction, LIMIT value",
}


# ==============================================================================
# VERIFIER PROMPT - Confidence scoring
# ==============================================================================

VERIFIER_PROMPT_V3 = """You are a SQL expert evaluating query correctness.

Database Schema and Question:
{question}

SQL Query to evaluate:
```sql
{sql}
```

Execution Status: {exec_status}

Evaluate this query on the following criteria (1-10 each):

1. **SYNTAX** (1-10): Is the SQL syntactically correct for SQLite?
2. **SCHEMA** (1-10): Does it use correct table and column names from the schema?
3. **LOGIC** (1-10): Does the query logic match what the question asks?
   - Are the JOIN conditions correct?
   - Are the WHERE conditions appropriate?
   - Are the aggregations/groupings correct?
4. **COMPLETENESS** (1-10): Does it answer the FULL question without missing parts?

Output ONLY in this exact format:
```
SYNTAX: [score]
SCHEMA: [score]
LOGIC: [score]
COMPLETENESS: [score]
CONFIDENCE: [overall 1-10]
ISSUES: [brief list of issues, or "None"]
```
"""


# ==============================================================================
# Prompt Builder Functions
# ==============================================================================

def build_elicit_prompt_v3(question: str) -> str:
    """Build elicit prompt with decomposition."""
    return ELICIT_PROMPT_V3.format(question=question)


def build_mutation_prompt_v3(
    question: str,
    skeleton: str,
    base_sql: str,
    exec_status: str,
    mutation_target: str
) -> str:
    """Build skeleton-constrained mutation prompt."""
    instructions = MUTATION_INSTRUCTIONS.get(mutation_target, "Make any improvements you see fit.")
    return MUTATION_PROMPT_V3.format(
        question=question,
        skeleton=skeleton,
        base_sql=base_sql,
        exec_status=exec_status,
        mutation_target=mutation_target,
        mutation_instructions=instructions
    )


def build_verifier_prompt_v3(question: str, sql: str, exec_status: str) -> str:
    """Build verifier prompt."""
    return VERIFIER_PROMPT_V3.format(
        question=question,
        sql=sql,
        exec_status=exec_status
    )


def parse_verifier_response(response: str) -> Dict[str, Any]:
    """Parse verifier response to extract scores."""
    result = {
        'syntax': 5,
        'schema': 5,
        'logic': 5,
        'completeness': 5,
        'confidence': 5,
        'issues': ''
    }

    patterns = {
        'syntax': r'SYNTAX:\s*(\d+)',
        'schema': r'SCHEMA:\s*(\d+)',
        'logic': r'LOGIC:\s*(\d+)',
        'completeness': r'COMPLETENESS:\s*(\d+)',
        'confidence': r'CONFIDENCE:\s*(\d+)',
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            try:
                result[key] = min(10, max(1, int(match.group(1))))
            except ValueError:
                pass

    issues_match = re.search(r'ISSUES:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
    if issues_match:
        result['issues'] = issues_match.group(1).strip()

    return result
