"""
DSPy Modules for V2 Execution-based Prompts.

Aligned with: src/prompt/v2_execution.py

Modules:
1. V2ElicitModule - corresponds to SQL_ELICIT_SYSTEM + SQL_ELICIT_INSTRUCTIONS
2. V2AggregationModule - corresponds to SQL_AGGREGATION_SYSTEM + SQL_AGGREGATION_INSTRUCTIONS
"""

import dspy
from typing import List, Dict, Any


# ==============================================================================
# V2 Elicit Module
# Corresponds to: SQL_ELICIT_SYSTEM + SQL_ELICIT_INSTRUCTIONS
# ==============================================================================

class V2ElicitSignature(dspy.Signature):
    """Generate SQL from scratch given a database schema and question.

    You are a data science expert. Below, you are provided with a database schema
    and a natural language question. Your task is to understand the schema and
    generate a valid SQL query to answer the question.

    Instructions:
    - Only output the information asked in the question
    - The generated query should return all information asked without missing or extra
    - Think through the steps before writing the query

    IMPORTANT - Pay attention to column data types:
    - `text` columns need quotes: WHERE col = 'value'
    - `integer` columns should NOT have quotes: WHERE col = 123
    - `text` columns storing numeric strings must use quotes to preserve leading zeros
    """

    # Input
    question: str = dspy.InputField(
        desc="Database schema and natural language question"
    )

    # Output
    sql: str = dspy.OutputField(
        desc="Generated SQL query in ```sql ``` tags"
    )


class V2ElicitModule(dspy.Module):
    """
    V2 SQL Elicit Module (First Round).

    Generates SQL from scratch given schema and question.
    This module directly corresponds to build_elicit_prompt() in v2_execution.py.
    """

    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(V2ElicitSignature)

    def forward(self, question: str) -> dspy.Prediction:
        """
        Generate SQL from scratch.

        Args:
            question: Database schema and natural language question

        Returns:
            Prediction with sql field
        """
        return self.generate(question=question)


# ==============================================================================
# V2 Aggregation Module
# Corresponds to: SQL_AGGREGATION_SYSTEM + SQL_AGGREGATION_INSTRUCTIONS
# ==============================================================================

class V2AggregationSignature(dspy.Signature):
    """Improve SQL by analyzing execution results of candidate queries.

    You are a SQL expert tasked with improving SQL queries.
    You are given a database schema, a question, and several candidate SQL queries.
    Each candidate has been executed - some may have syntax errors or return empty results.

    Instructions:
    - Candidates marked [SYNTAX ERROR] have invalid syntax - learn from their mistakes
    - Candidates marked [EMPTY RESULT] executed but returned no rows - may have overly restrictive conditions
    - Candidates marked [HAS RESULT: N rows] successfully returned data - these are more likely correct
    - Candidates marked [TIMEOUT] took too long - may have inefficient queries
    - Prefer candidates that executed successfully and returned results
    - Identify common patterns among successful candidates
    - Fix syntax errors and logic issues from failed candidates
    """

    # Inputs
    question: str = dspy.InputField(
        desc="Database schema and natural language question"
    )
    candidates_info: str = dspy.InputField(
        desc="Candidate SQL queries with execution results (status tags like [HAS RESULT], [SYNTAX ERROR], etc.)"
    )

    # Output
    improved_sql: str = dspy.OutputField(
        desc="Improved SQL query in ```sql ``` tags"
    )


class V2AggregationModule(dspy.Module):
    """
    V2 SQL Aggregation Module (Subsequent Rounds).

    Improves SQL by analyzing candidate queries with execution results.
    This module directly corresponds to build_aggregation_prompt() in v2_execution.py.
    """

    def __init__(self):
        super().__init__()
        self.aggregate = dspy.ChainOfThought(V2AggregationSignature)

    def forward(
        self,
        question: str,
        candidates_with_exec_info: List[Dict[str, Any]]
    ) -> dspy.Prediction:
        """
        Aggregate candidates into improved SQL.

        Args:
            question: Database schema and natural language question
            candidates_with_exec_info: List of dicts with keys:
                - sql: SQL query string
                - syntax_valid: bool
                - has_result: bool
                - num_rows: int (if has_result)
                - error_msg: str (if syntax error)
                - timeout: bool

        Returns:
            Prediction with improved_sql field
        """
        # Format candidates (same logic as build_aggregation_prompt)
        candidates_parts = []

        # Sort by execution success
        def sort_key(c):
            if c.get('has_result'):
                return (2, c.get('num_rows', 0))
            elif c.get('syntax_valid'):
                return (1, 0)
            else:
                return (0, 0)

        sorted_candidates = sorted(candidates_with_exec_info, key=sort_key, reverse=True)

        for i, cand in enumerate(sorted_candidates, 1):
            sql_str = (cand.get('sql') or "").strip()

            # Build status tag
            if cand.get('timeout'):
                status = "[TIMEOUT]"
            elif not cand.get('syntax_valid'):
                error = cand.get('error_msg', 'unknown error')
                if len(error) > 100:
                    error = error[:100] + "..."
                status = f"[SYNTAX ERROR: {error}]"
            elif cand.get('has_result'):
                num_rows = cand.get('num_rows', '?')
                status = f"[HAS RESULT: {num_rows} rows]"
            else:
                status = "[EMPTY RESULT]"

            candidates_parts.append(f"---- Candidate {i} {status} ----\n{sql_str}")

        candidates_info = "\n\n".join(candidates_parts)

        return self.aggregate(
            question=question,
            candidates_info=candidates_info
        )
