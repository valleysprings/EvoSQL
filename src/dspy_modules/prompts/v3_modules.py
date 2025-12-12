"""
DSPy Modules for V3 Skeleton-based Prompts.

Aligned with: src/prompt/v3_skeleton.py

Modules:
1. V3MutationModule - corresponds to SQL_MUTATION_SYSTEM + SQL_MUTATION_TEMPLATE
2. V3ScoreAndTargetModule - corresponds to SQL_SCORE_AND_TARGET_PROMPT
"""

import dspy
from typing import List, Optional


# ==============================================================================
# V3 Mutation Module
# Corresponds to: SQL_MUTATION_SYSTEM + SQL_MUTATION_TEMPLATE
# ==============================================================================

class V3MutationSignature(dspy.Signature):
    """Generate improved SQL by mutating specific parts of a query.

    You are a SQL expert. You are given:
    1. A database schema and question
    2. A SQL skeleton (structural template)
    3. Previous candidate that follows this skeleton

    Your task: Generate an IMPROVED SQL query by modifying specific parts.
    Focus on the specified mutation target.

    IMPORTANT - Pay attention to column data types in the schema:
    - `text` columns need quotes: WHERE col = 'value'
    - `integer` columns should NOT have quotes: WHERE col = 123
    - `text` columns storing numeric strings must use quotes to preserve leading zeros
    """

    # Inputs
    question: str = dspy.InputField(
        desc="Database schema and natural language question"
    )
    skeleton: str = dspy.InputField(
        desc="SQL skeleton (structural template)"
    )
    previous_sql: str = dspy.InputField(
        desc="Previous candidate SQL query"
    )
    mutation_target: str = dspy.InputField(
        desc="Part to mutate: SELECT, FROM, JOIN, WHERE, GROUP_BY, HAVING, ORDER_BY, LIMIT, AGGREGATION, DISTINCT, SUBQUERY, or GENERAL"
    )
    mutation_instruction: str = dspy.InputField(
        desc="Specific instruction for this mutation target"
    )

    # Output
    improved_sql: str = dspy.OutputField(
        desc="Improved SQL query in ```sql ``` tags"
    )


class V3MutationModule(dspy.Module):
    """
    V3 SQL Mutation Module.

    Generates improved SQL by mutating specific parts of a skeleton-based query.
    This module directly corresponds to build_mutation_prompt() in v3_skeleton.py.
    """

    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(V3MutationSignature)

    def forward(
        self,
        question: str,
        skeleton: str,
        previous_sql: str,
        mutation_target: str = "GENERAL",
        mutation_instruction: str = ""
    ) -> dspy.Prediction:
        """
        Generate improved SQL.

        Args:
            question: Database schema and question
            skeleton: SQL skeleton template
            previous_sql: Previous candidate SQL
            mutation_target: Which part to mutate
            mutation_instruction: Specific instruction

        Returns:
            Prediction with improved_sql field
        """
        return self.generate(
            question=question,
            skeleton=skeleton,
            previous_sql=previous_sql,
            mutation_target=mutation_target,
            mutation_instruction=mutation_instruction
        )


# ==============================================================================
# V3 Score and Target Module
# Corresponds to: SQL_SCORE_AND_TARGET_PROMPT
# ==============================================================================

class V3ScoreAndTargetSignature(dspy.Signature):
    """Evaluate SQL query and decide mutation target.

    You are a SQL expert evaluating query correctness and deciding if mutation is needed.

    Part 1: Evaluate the query (1-10 each)
    1. SYNTAX: Is the SQL syntactically correct for SQLite?
    2. SCHEMA: Does it use correct table and column names?
       - IMPORTANT: Check column data types!
       - text columns need quotes, integer columns should NOT have quotes
    3. LOGIC: Does the query logic match what the question asks?
    4. COMPLETENESS: Does it answer the FULL question?

    Part 2: Decide mutation target
    If the query needs improvement, select which part to mutate.
    If correct (CONFIDENCE >= 9), select "NONE".
    """

    # Inputs
    question: str = dspy.InputField(
        desc="Database schema and natural language question"
    )
    sql: str = dspy.InputField(
        desc="SQL query to evaluate"
    )
    exec_status: str = dspy.InputField(
        desc="Execution status: SUCCESS, SYNTAX ERROR, EMPTY, TIMEOUT",
        default="Not executed"
    )
    targets_list: str = dspy.InputField(
        desc="Available mutation targets with descriptions"
    )

    # Outputs - scores
    syntax_score: int = dspy.OutputField(desc="SYNTAX score 1-10")
    schema_score: int = dspy.OutputField(desc="SCHEMA score 1-10")
    logic_score: int = dspy.OutputField(desc="LOGIC score 1-10")
    completeness_score: int = dspy.OutputField(desc="COMPLETENESS score 1-10")
    confidence: int = dspy.OutputField(desc="Overall CONFIDENCE 1-10")
    issues: str = dspy.OutputField(desc="Brief list of issues, or 'None'")
    target: str = dspy.OutputField(
        desc="Mutation target: SELECT, FROM, JOIN, WHERE, GROUP_BY, HAVING, ORDER_BY, LIMIT, AGGREGATION, DISTINCT, SUBQUERY, or NONE"
    )


class V3ScoreAndTargetModule(dspy.Module):
    """
    V3 Score and Target Selection Module.

    Evaluates SQL query quality and decides which part to mutate.
    This module directly corresponds to build_score_and_target_prompt() in v3_skeleton.py.
    """

    # Default mutation targets (same as MUTATION_TARGETS in v3_skeleton.py)
    MUTATION_TARGETS = [
        "SELECT", "FROM", "JOIN", "WHERE", "GROUP_BY", "HAVING",
        "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY", "NONE"
    ]

    # Target instructions (same as MUTATION_INSTRUCTIONS in v3_skeleton.py)
    MUTATION_INSTRUCTIONS = {
        "SELECT": "Fix column selection and aliases.",
        "FROM": "Fix table selection.",
        "JOIN": "Fix or add joins: join types, join conditions.",
        "WHERE": "Fix or add WHERE: filter conditions, comparisons.",
        "GROUP_BY": "Fix or add GROUP BY.",
        "HAVING": "Fix or add HAVING for post-aggregation filtering.",
        "ORDER_BY": "Fix or add ORDER BY: sorting columns and direction.",
        "LIMIT": "Fix or add LIMIT value.",
        "AGGREGATION": "Fix or add aggregation functions (COUNT, SUM, AVG, MAX, MIN).",
        "DISTINCT": "Add or remove DISTINCT as needed.",
        "SUBQUERY": "Fix or add subquery: structure, placement, logic.",
        "NONE": "The query looks correct. No mutation needed.",
    }

    def __init__(self):
        super().__init__()
        self.evaluate = dspy.Predict(V3ScoreAndTargetSignature)

    def forward(
        self,
        question: str,
        sql: str,
        exec_status: str = "Not executed",
        available_targets: Optional[List[str]] = None
    ) -> dspy.Prediction:
        """
        Evaluate SQL and select mutation target.

        Args:
            question: Database schema and question
            sql: SQL query to evaluate
            exec_status: Execution status string
            available_targets: List of valid targets (defaults to all)

        Returns:
            Prediction with scores and target
        """
        if available_targets is None:
            available_targets = self.MUTATION_TARGETS

        # Build targets list string (same format as v3_skeleton.py)
        targets_list = "\n".join([
            f"- {t}: {self.MUTATION_INSTRUCTIONS.get(t, '')}"
            for t in available_targets
        ])

        result = self.evaluate(
            question=question,
            sql=sql,
            exec_status=exec_status,
            targets_list=targets_list
        )

        # Post-process scores to ensure valid range
        for field in ['syntax_score', 'schema_score', 'logic_score',
                      'completeness_score', 'confidence']:
            try:
                value = int(getattr(result, field, 5))
                value = max(1, min(10, value))
                setattr(result, field, value)
            except (ValueError, TypeError):
                setattr(result, field, 5)

        # Validate target
        target = getattr(result, 'target', 'NONE')
        if isinstance(target, str):
            target = target.upper().strip()
            # Handle common variations
            if target in ('GROUP', 'GROUPBY'):
                target = 'GROUP_BY'
            elif target in ('ORDER', 'ORDERBY'):
                target = 'ORDER_BY'

        if target not in self.MUTATION_TARGETS:
            target = 'NONE'  # Default fallback

        result.target = target

        return result
