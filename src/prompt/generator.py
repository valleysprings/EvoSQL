"""
Generator Prompt Templates and Constants.

Contains only raw templates and constants - no logic.
Prompt building functions are in base/generator.py.
"""

# ==============================================================================
# AGGREGATION PROMPT TEMPLATES
# ==============================================================================

# Lineage: Aggregated mutation with critic analysis
AGGREGATED_MUTATION_TEMPLATE = """{question}

## {num_candidates} Candidates with Critic Analysis:

{candidates_section}

Think all the adjustments TODO. Fix the issues above. Output A SINGLE Refined SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```
"""

# Adaptive: Aggregated mutation with experience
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

# ==============================================================================
# ITERATION PROMPTS
# ==============================================================================

# Non-exec aggregation (simple)
NONE_EXEC_TASK = '''Analyze these candidate SQL queries and generate a correct, improved version.'''

NONE_EXEC_INSTRUCTIONS = """
Compare the candidates:
- Identify which approaches are correct vs incorrect
- Combine the best ideas from multiple candidates
- Fix any errors found

Output your improved SQL in ```sql``` tags like this:

```sql
SELECT column FROM table WHERE condition;
```"""

# Exec-based aggregation
EXEC_TASK = "Analyze these SQL candidates (with execution results) and generate an improved query."

EXEC_INSTRUCTIONS = """
Guide:
- [HAS RESULT] = likely correct, prefer these
- [EMPTY RESULT] = wrong filter/join
- [SYNTAX ERROR] = fix the mistakes
- [TIMEOUT] = inefficient query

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
