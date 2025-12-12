"""
DSPy Modules for V1 RSA (Random Sample Aggregation) Prompts.

Aligned with: src/prompt/v1_rsa.py

Modules:
1. V1RSAModule - corresponds to RSA_SQL_SYSTEM + RSA_SQL_INSTRUCTIONS
"""

import dspy
from typing import List


# ==============================================================================
# V1 RSA Module
# Corresponds to: RSA_SQL_SYSTEM + RSA_SQL_INSTRUCTIONS
# ==============================================================================

class V1RSASignature(dspy.Signature):
    """Aggregate multiple candidate SQL queries into an improved one.

    You are a data science expert. Below, you are provided with a database schema
    and a natural language question. You are also given several candidate SQL queries
    that attempt to answer the question. Some candidates may be incorrect or contain errors.

    Your task:
    - Carefully analyze each candidate
    - Identify their strengths and weaknesses
    - Aggregate the useful ideas to produce a single, high-quality SQL query
    - If candidates disagree, reason about which approach is correct based on
      the database schema and question requirements
    """

    # Inputs
    question: str = dspy.InputField(
        desc="Database schema and natural language question"
    )
    candidates: str = dspy.InputField(
        desc="Candidate SQL queries (may contain mistakes)"
    )

    # Output
    aggregated_sql: str = dspy.OutputField(
        desc="Improved and correct SQL query in ```sql ``` tags"
    )


class V1RSAModule(dspy.Module):
    """
    V1 RSA (Random Sample Aggregation) Module.

    Aggregates multiple candidate SQL queries into an improved one.
    This module directly corresponds to build_rsa_aggregate_prompt() in v1_rsa.py.
    """

    def __init__(self):
        super().__init__()
        self.aggregate = dspy.ChainOfThought(V1RSASignature)

    def forward(
        self,
        question: str,
        candidate_answers: List[str]
    ) -> dspy.Prediction:
        """
        Aggregate candidates into improved SQL.

        Args:
            question: Database schema and natural language question
            candidate_answers: List of candidate SQL queries

        Returns:
            Prediction with aggregated_sql field
        """
        # Format candidates (same as build_rsa_aggregate_prompt)
        candidates_parts = []
        for i, ans in enumerate(candidate_answers, 1):
            ans_str = (ans or "").strip()
            candidates_parts.append(f"---- Candidate {i} ----\n{ans_str}")

        candidates = "\n\n".join(candidates_parts)

        return self.aggregate(
            question=question,
            candidates=candidates
        )
