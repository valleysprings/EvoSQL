"""
Inference prompts for SQL generation.

Used during model inference/evaluation phase for all models.
"""

# ==============================================================================
# INFERENCE INPUT PROMPT - Standard SQL generation input format
# ==============================================================================

INPUT_PROMPT_TEMPLATE = '''Task Overview:
You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question.

Database Engine:
{db_engine}

Database Schema:
{db_details}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.
- Note that while the reasoning process and SQL query need to be enclosed within <think> </think> and <answer> </answer> tags respectively, this should not affect the quality of the SQL generation.
- The answer must contain the SQL query within ```sql ``` tags.

Output Format:
In your answer, please enclose the generated SQL query in a code block:
```sql
-- Your SQL query
```

Take a deep breath and think step by step to find the correct SQL query.
'''


def build_inference_prompt(
    db_engine: str,
    db_details: str,
    question: str
) -> str:
    """
    Build inference prompt for SQL generation.

    Args:
        db_engine: Database engine type (e.g., "SQLite")
        db_details: Database schema details
        question: Natural language question

    Returns:
        Formatted prompt string
    """
    return INPUT_PROMPT_TEMPLATE.format(
        db_engine=db_engine,
        db_details=db_details,
        question=question
    )
