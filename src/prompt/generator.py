"""
Generator Prompt Templates and Constants.

Contains only raw templates and constants - no logic.
Prompt building functions are in base/generator.py.
"""

# ==============================================================================
# AGGREGATION PROMPT TEMPLATES
# ==============================================================================

# Co-evolve: aggregated mutation with critic diagnosis
AGGREGATED_MUTATION_TEMPLATE = """{question}

## {num_candidates} Candidate Cards
Each card summarizes the current SQL, its evidence, the main discrepancy, and the next repair focus.

{candidates_section}

Synthesize the strongest ideas across the cards. Fix the diagnosed issues and output exactly ONE refined SQL in ```sql``` tags:

```sql
SELECT column FROM table WHERE condition;
```
"""

# Adaptive: aggregated mutation with experience
AGGREGATED_MUTATION_ADAPTIVE_TEMPLATE = """{question}

## Accumulated Experience (Auxiliary SQL Results)
{experience_section}

## {num_candidates} Candidate Cards
{candidates_section}

Use the experience and candidate diagnosis to produce exactly ONE improved SQL in ```sql``` tags:

```sql
SELECT column FROM table WHERE condition;
```
"""

# ==============================================================================
# ITERATION PROMPTS
# ==============================================================================

# Non-exec aggregation
NONE_EXEC_TASK = '''Compare these candidate SQL queries and generate the best improved version.'''

NONE_EXEC_INSTRUCTIONS = """
Guide:
- Use only the question, schema, and candidate SQLs
- Compare approaches and identify likely semantic mistakes
- Combine the best ideas from multiple candidates
- Output one corrected SQL

Output your improved SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```"""

# Exec-based aggregation
EXEC_TASK = "Compare these SQL candidates with execution evidence and generate one improved query."

EXEC_INSTRUCTIONS = """
Guide:
- Prefer candidates whose execution evidence matches the question better
- [HAS RESULT] suggests the query is executable, but semantics may still be wrong
- [EMPTY RESULT] often indicates a wrong filter or join path
- [SYNTAX ERROR] means the structure must be repaired
- [TIMEOUT] suggests an inefficient or pathological query

Output your improved SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```"""

# ==============================================================================
# AUXILIARY SQL GENERATION TEMPLATE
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
