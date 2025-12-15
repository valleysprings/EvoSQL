"""
Clause-Level Error Detector

Core component that detects errors at the clause level.
Can use either:
1. Rule-based comparison (when gold SQL is available)
2. Trained model (for inference without gold SQL)
"""

import re
import json
import os
import sys
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass

# Handle both package and standalone imports
try:
    from .error_types import (
        ClauseType, ErrorType, ClauseError, DetectionResult,
        classify_error_severity
    )
except ImportError:
    # Standalone import
    sys.path.insert(0, os.path.dirname(__file__))
    from error_types import (
        ClauseType, ErrorType, ClauseError, DetectionResult,
        classify_error_severity
    )

# Import from utils - handle path correctly
_src_dir = os.path.dirname(os.path.dirname(__file__))  # src/
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from utils.parser.sql import SQLParser, ParsedSQL


# ==============================================================================
# Prompts for LLM-based Detection
# ==============================================================================

DETECTOR_SYSTEM_PROMPT = """You are a SQL error detection expert. Your task is to analyze SQL queries and identify clause-level errors.

For each SQL query, you should:
1. Check if the query is syntactically correct
2. Check if the query semantically matches what the question asks
3. Identify specific errors at the clause level (SELECT, FROM, WHERE, JOIN, GROUP BY, ORDER BY, etc.)

Output your analysis in JSON format."""

DETECTOR_USER_PROMPT = """Question: {question}

Database Schema:
{schema}

SQL Query to analyze:
```sql
{sql}
```

{execution_info}

Analyze this SQL query and identify any errors. Output in this exact JSON format:
```json
{{
  "is_correct": true/false,
  "clause_errors": [
    {{
      "clause": "WHERE/SELECT/FROM/JOIN/GROUP_BY/ORDER_BY/HAVING",
      "error_type": "specific error type",
      "description": "what is wrong and why",
      "original": "the problematic part",
      "suggested": "the suggested fix"
    }}
  ],
  "confidence": 0.0-1.0
}}
```

If the SQL is correct, return:
```json
{{
  "is_correct": true,
  "clause_errors": [],
  "confidence": 0.95
}}
```
"""


class ClauseErrorDetector:
    """
    Detects clause-level errors in SQL queries.

    Supports two modes:
    1. Rule-based: Compare with gold SQL (for training data generation)
    2. Model-based: Use trained model (for inference)
    """

    def __init__(
        self,
        model=None,
        tokenizer=None,
        use_execution_feedback: bool = True,
        db_executor=None,
    ):
        """
        Initialize detector.

        Args:
            model: Trained detection model (None for rule-based only)
            tokenizer: Tokenizer for the model
            use_execution_feedback: Whether to use execution results as signals
            db_executor: Database executor for running queries
        """
        self.model = model
        self.tokenizer = tokenizer
        self.use_execution_feedback = use_execution_feedback
        self.db_executor = db_executor
        self.parser = SQLParser()

    # ==========================================================================
    # Rule-Based Detection (with Gold SQL)
    # ==========================================================================

    def detect_with_gold(
        self,
        pred_sql: str,
        gold_sql: str,
        question: str,
        schema: str = "",
        db_path: str = None,
    ) -> DetectionResult:
        """
        Detect errors by comparing with gold SQL.

        This is used for generating training data.
        """
        errors = []

        # Parse both SQLs
        pred_parsed = self.parser.parse(pred_sql)
        gold_parsed = self.parser.parse(gold_sql)

        # Check if pred SQL is valid
        if not pred_parsed.is_valid:
            errors.append(ClauseError(
                clause=ClauseType.SELECT,  # Default
                error_type=ErrorType.SYNTAX_ERROR,
                description=f"Syntax error: {pred_parsed.parse_error}",
                original=pred_sql,
                suggested=gold_sql,
            ))
            return DetectionResult(
                is_correct=False,
                clause_errors=errors,
                confidence=1.0,
            )

        # Compare each clause
        errors.extend(self._compare_select(pred_parsed, gold_parsed, question))
        errors.extend(self._compare_from(pred_parsed, gold_parsed))
        errors.extend(self._compare_where(pred_parsed, gold_parsed, question))
        errors.extend(self._compare_join(pred_parsed, gold_parsed))
        errors.extend(self._compare_group_by(pred_parsed, gold_parsed))
        errors.extend(self._compare_having(pred_parsed, gold_parsed))
        errors.extend(self._compare_order_by(pred_parsed, gold_parsed))
        errors.extend(self._compare_limit(pred_parsed, gold_parsed))

        # Add execution-based verification if available
        if db_path and self.use_execution_feedback:
            exec_errors = self._check_execution(pred_sql, gold_sql, db_path)
            # Only add exec errors if they provide new information
            for exec_err in exec_errors:
                if not any(e.error_type == exec_err.error_type for e in errors):
                    errors.append(exec_err)

        return DetectionResult(
            is_correct=len(errors) == 0,
            clause_errors=errors,
            confidence=1.0 if len(errors) == 0 else 0.9,
        )

    def _compare_select(
        self,
        pred: ParsedSQL,
        gold: ParsedSQL,
        question: str
    ) -> List[ClauseError]:
        """Compare SELECT clauses."""
        errors = []

        # Check DISTINCT
        if pred.has_distinct != gold.has_distinct:
            if gold.has_distinct:
                errors.append(ClauseError(
                    clause=ClauseType.SELECT,
                    error_type=ErrorType.SELECT_MISSING_DISTINCT,
                    description="Missing DISTINCT keyword",
                    original=pred.select_clause,
                    suggested=f"DISTINCT {gold.select_clause}",
                ))
            else:
                errors.append(ClauseError(
                    clause=ClauseType.SELECT,
                    error_type=ErrorType.SELECT_EXTRA_DISTINCT,
                    description="Unnecessary DISTINCT keyword",
                    original=pred.select_clause,
                    suggested=gold.select_clause,
                ))

        # Compare columns (normalized)
        pred_cols = set(self._normalize_column_list(pred.select_columns))
        gold_cols = set(self._normalize_column_list(gold.select_columns))

        missing = gold_cols - pred_cols
        extra = pred_cols - gold_cols

        if missing:
            errors.append(ClauseError(
                clause=ClauseType.SELECT,
                error_type=ErrorType.SELECT_MISSING_COLUMNS,
                description=f"Missing columns: {', '.join(missing)}",
                original=pred.select_clause,
                suggested=gold.select_clause,
                details={'missing_columns': list(missing)}
            ))

        if extra:
            errors.append(ClauseError(
                clause=ClauseType.SELECT,
                error_type=ErrorType.SELECT_EXTRA_COLUMNS,
                description=f"Extra columns not needed: {', '.join(extra)}",
                original=pred.select_clause,
                suggested=gold.select_clause,
                details={'extra_columns': list(extra)}
            ))

        # Check aggregations
        pred_aggs = self._extract_aggregations(pred.select_clause)
        gold_aggs = self._extract_aggregations(gold.select_clause)

        if pred_aggs != gold_aggs:
            if gold_aggs and not pred_aggs:
                errors.append(ClauseError(
                    clause=ClauseType.SELECT,
                    error_type=ErrorType.SELECT_MISSING_AGGREGATION,
                    description=f"Missing aggregation: {gold_aggs}",
                    original=pred.select_clause,
                    suggested=gold.select_clause,
                ))
            elif pred_aggs and gold_aggs:
                errors.append(ClauseError(
                    clause=ClauseType.SELECT,
                    error_type=ErrorType.SELECT_WRONG_AGGREGATION,
                    description=f"Wrong aggregation: used {pred_aggs}, should be {gold_aggs}",
                    original=pred.select_clause,
                    suggested=gold.select_clause,
                ))

        return errors

    def _compare_from(self, pred: ParsedSQL, gold: ParsedSQL) -> List[ClauseError]:
        """Compare FROM clauses."""
        errors = []

        pred_tables = set(self._normalize_table_list(pred.from_tables))
        gold_tables = set(self._normalize_table_list(gold.from_tables))

        missing = gold_tables - pred_tables
        extra = pred_tables - gold_tables

        if missing:
            errors.append(ClauseError(
                clause=ClauseType.FROM,
                error_type=ErrorType.FROM_MISSING_TABLE,
                description=f"Missing table(s): {', '.join(missing)}",
                original=pred.from_clause,
                suggested=gold.from_clause,
            ))

        if extra:
            errors.append(ClauseError(
                clause=ClauseType.FROM,
                error_type=ErrorType.FROM_EXTRA_TABLE,
                description=f"Extra table(s) not needed: {', '.join(extra)}",
                original=pred.from_clause,
                suggested=gold.from_clause,
            ))

        return errors

    def _compare_where(
        self,
        pred: ParsedSQL,
        gold: ParsedSQL,
        question: str
    ) -> List[ClauseError]:
        """Compare WHERE clauses."""
        errors = []

        # Check if WHERE is missing/extra
        if gold.where_clause and not pred.where_clause:
            errors.append(ClauseError(
                clause=ClauseType.WHERE,
                error_type=ErrorType.WHERE_MISSING_CONDITION,
                description="Missing WHERE clause",
                original="",
                suggested=gold.where_clause,
            ))
            return errors

        if pred.where_clause and not gold.where_clause:
            errors.append(ClauseError(
                clause=ClauseType.WHERE,
                error_type=ErrorType.WHERE_EXTRA_CONDITION,
                description="Unnecessary WHERE clause",
                original=pred.where_clause,
                suggested="",
            ))
            return errors

        if not pred.where_clause and not gold.where_clause:
            return errors

        # Detailed comparison of WHERE conditions
        # Check for operator errors (common mistake: > vs >=)
        operator_error = self._check_operator_error(pred.where_clause, gold.where_clause, question)
        if operator_error:
            errors.append(operator_error)

        # Check for value errors
        value_error = self._check_value_error(pred.where_clause, gold.where_clause)
        if value_error:
            errors.append(value_error)

        # Check for logic errors (AND/OR)
        logic_error = self._check_logic_error(pred.where_clause, gold.where_clause)
        if logic_error:
            errors.append(logic_error)

        return errors

    def _check_operator_error(
        self,
        pred_where: str,
        gold_where: str,
        question: str
    ) -> Optional[ClauseError]:
        """Check for operator errors in WHERE clause."""
        # Common patterns that indicate operator errors
        patterns = {
            ('at least', '>=', '>'),
            ('at most', '<=', '<'),
            ('more than', '>', '>='),
            ('less than', '<', '<='),
            ('exactly', '=', ('>', '<', '>=', '<=')),
        }

        question_lower = question.lower()

        for keyword, correct_op, wrong_ops in patterns:
            if keyword in question_lower:
                if isinstance(wrong_ops, str):
                    wrong_ops = (wrong_ops,)
                for wrong_op in wrong_ops:
                    if wrong_op in pred_where and correct_op in gold_where:
                        return ClauseError(
                            clause=ClauseType.WHERE,
                            error_type=ErrorType.WHERE_WRONG_OPERATOR,
                            description=f"Wrong operator: used '{wrong_op}' but should be '{correct_op}' for '{keyword}'",
                            original=pred_where,
                            suggested=gold_where,
                        )

        return None

    def _check_value_error(self, pred_where: str, gold_where: str) -> Optional[ClauseError]:
        """Check for value errors in WHERE clause."""
        # Extract string values
        pred_values = set(re.findall(r"'([^']*)'", pred_where))
        gold_values = set(re.findall(r"'([^']*)'", gold_where))

        if pred_values != gold_values:
            return ClauseError(
                clause=ClauseType.WHERE,
                error_type=ErrorType.WHERE_WRONG_VALUE,
                description=f"Wrong value(s) in WHERE condition",
                original=pred_where,
                suggested=gold_where,
                details={
                    'pred_values': list(pred_values),
                    'gold_values': list(gold_values)
                }
            )

        return None

    def _check_logic_error(self, pred_where: str, gold_where: str) -> Optional[ClauseError]:
        """Check for AND/OR logic errors."""
        pred_and = pred_where.upper().count(' AND ')
        pred_or = pred_where.upper().count(' OR ')
        gold_and = gold_where.upper().count(' AND ')
        gold_or = gold_where.upper().count(' OR ')

        if (pred_and > 0 and gold_or > 0 and pred_or == 0) or \
           (pred_or > 0 and gold_and > 0 and pred_and == 0):
            return ClauseError(
                clause=ClauseType.WHERE,
                error_type=ErrorType.WHERE_WRONG_LOGIC,
                description="Wrong logical operator (AND vs OR)",
                original=pred_where,
                suggested=gold_where,
            )

        return None

    def _compare_join(self, pred: ParsedSQL, gold: ParsedSQL) -> List[ClauseError]:
        """Compare JOIN clauses."""
        errors = []

        pred_joins = len(pred.join_clauses)
        gold_joins = len(gold.join_clauses)

        if gold_joins > 0 and pred_joins == 0:
            errors.append(ClauseError(
                clause=ClauseType.JOIN,
                error_type=ErrorType.JOIN_MISSING,
                description=f"Missing JOIN (expected {gold_joins} join(s))",
                original="",
                suggested="; ".join(gold.join_clauses),
            ))
        elif pred_joins > 0 and gold_joins == 0:
            errors.append(ClauseError(
                clause=ClauseType.JOIN,
                error_type=ErrorType.JOIN_EXTRA,
                description="Unnecessary JOIN",
                original="; ".join(pred.join_clauses),
                suggested="",
            ))
        elif pred_joins != gold_joins:
            errors.append(ClauseError(
                clause=ClauseType.JOIN,
                error_type=ErrorType.JOIN_WRONG_CONDITION,
                description=f"Wrong number of JOINs: {pred_joins} vs expected {gold_joins}",
                original="; ".join(pred.join_clauses),
                suggested="; ".join(gold.join_clauses),
            ))

        return errors

    def _compare_group_by(self, pred: ParsedSQL, gold: ParsedSQL) -> List[ClauseError]:
        """Compare GROUP BY clauses."""
        errors = []

        if gold.group_by_clause and not pred.group_by_clause:
            errors.append(ClauseError(
                clause=ClauseType.GROUP_BY,
                error_type=ErrorType.GROUP_BY_MISSING,
                description="Missing GROUP BY clause",
                original="",
                suggested=gold.group_by_clause,
            ))
        elif pred.group_by_clause and not gold.group_by_clause:
            errors.append(ClauseError(
                clause=ClauseType.GROUP_BY,
                error_type=ErrorType.GROUP_BY_EXTRA,
                description="Unnecessary GROUP BY clause",
                original=pred.group_by_clause,
                suggested="",
            ))
        elif pred.group_by_clause and gold.group_by_clause:
            pred_cols = set(self._normalize_column_list(pred.group_by_columns))
            gold_cols = set(self._normalize_column_list(gold.group_by_columns))
            if pred_cols != gold_cols:
                errors.append(ClauseError(
                    clause=ClauseType.GROUP_BY,
                    error_type=ErrorType.GROUP_BY_WRONG_COLUMNS,
                    description="Wrong GROUP BY columns",
                    original=pred.group_by_clause,
                    suggested=gold.group_by_clause,
                ))

        return errors

    def _compare_having(self, pred: ParsedSQL, gold: ParsedSQL) -> List[ClauseError]:
        """Compare HAVING clauses."""
        errors = []

        if gold.having_clause and not pred.having_clause:
            errors.append(ClauseError(
                clause=ClauseType.HAVING,
                error_type=ErrorType.HAVING_MISSING,
                description="Missing HAVING clause",
                original="",
                suggested=gold.having_clause,
            ))
        elif pred.having_clause and not gold.having_clause:
            errors.append(ClauseError(
                clause=ClauseType.HAVING,
                error_type=ErrorType.HAVING_EXTRA,
                description="Unnecessary HAVING clause",
                original=pred.having_clause,
                suggested="",
            ))
        elif pred.having_clause and gold.having_clause:
            # Normalize and compare
            if self._normalize_clause(pred.having_clause) != self._normalize_clause(gold.having_clause):
                errors.append(ClauseError(
                    clause=ClauseType.HAVING,
                    error_type=ErrorType.HAVING_WRONG_CONDITION,
                    description="Wrong HAVING condition",
                    original=pred.having_clause,
                    suggested=gold.having_clause,
                ))

        return errors

    def _compare_order_by(self, pred: ParsedSQL, gold: ParsedSQL) -> List[ClauseError]:
        """Compare ORDER BY clauses."""
        errors = []

        if gold.order_by_clause and not pred.order_by_clause:
            errors.append(ClauseError(
                clause=ClauseType.ORDER_BY,
                error_type=ErrorType.ORDER_BY_MISSING,
                description="Missing ORDER BY clause",
                original="",
                suggested=gold.order_by_clause,
            ))
        elif pred.order_by_clause and not gold.order_by_clause:
            errors.append(ClauseError(
                clause=ClauseType.ORDER_BY,
                error_type=ErrorType.ORDER_BY_EXTRA,
                description="Unnecessary ORDER BY clause",
                original=pred.order_by_clause,
                suggested="",
            ))
        elif pred.order_by_clause and gold.order_by_clause:
            # Check direction
            pred_has_desc = 'DESC' in pred.order_by_clause.upper()
            gold_has_desc = 'DESC' in gold.order_by_clause.upper()
            if pred_has_desc != gold_has_desc:
                errors.append(ClauseError(
                    clause=ClauseType.ORDER_BY,
                    error_type=ErrorType.ORDER_BY_WRONG_DIRECTION,
                    description="Wrong ORDER BY direction (ASC vs DESC)",
                    original=pred.order_by_clause,
                    suggested=gold.order_by_clause,
                ))

        return errors

    def _compare_limit(self, pred: ParsedSQL, gold: ParsedSQL) -> List[ClauseError]:
        """Compare LIMIT clauses."""
        errors = []

        if gold.limit_clause and not pred.limit_clause:
            errors.append(ClauseError(
                clause=ClauseType.LIMIT,
                error_type=ErrorType.LIMIT_MISSING,
                description="Missing LIMIT clause",
                original="",
                suggested=gold.limit_clause,
            ))
        elif pred.limit_clause and not gold.limit_clause:
            errors.append(ClauseError(
                clause=ClauseType.LIMIT,
                error_type=ErrorType.LIMIT_EXTRA,
                description="Unnecessary LIMIT clause",
                original=pred.limit_clause,
                suggested="",
            ))
        elif pred.limit_clause and gold.limit_clause:
            if pred.limit_clause != gold.limit_clause:
                errors.append(ClauseError(
                    clause=ClauseType.LIMIT,
                    error_type=ErrorType.LIMIT_WRONG_VALUE,
                    description=f"Wrong LIMIT value: {pred.limit_clause} vs {gold.limit_clause}",
                    original=pred.limit_clause,
                    suggested=gold.limit_clause,
                ))

        return errors

    def _check_execution(
        self,
        pred_sql: str,
        gold_sql: str,
        db_path: str
    ) -> List[ClauseError]:
        """Check execution results for additional errors."""
        errors = []

        if not self.db_executor:
            return errors

        try:
            pred_result = self.db_executor.execute(pred_sql, db_path)
            gold_result = self.db_executor.execute(gold_sql, db_path)

            if pred_result.get('error'):
                errors.append(ClauseError(
                    clause=ClauseType.SELECT,
                    error_type=ErrorType.SYNTAX_ERROR,
                    description=f"Execution error: {pred_result['error']}",
                    original=pred_sql,
                    suggested=gold_sql,
                ))
            elif pred_result.get('rows') != gold_result.get('rows'):
                errors.append(ClauseError(
                    clause=ClauseType.SELECT,
                    error_type=ErrorType.SEMANTIC_ERROR,
                    description="Execution results don't match gold SQL",
                    original=f"Returns {len(pred_result.get('rows', []))} rows",
                    suggested=f"Expected {len(gold_result.get('rows', []))} rows",
                ))

        except Exception as e:
            pass  # Ignore execution errors for now

        return errors

    # ==========================================================================
    # Helper Methods
    # ==========================================================================

    def _normalize_column_list(self, columns: List) -> List[str]:
        """Normalize column names for comparison."""
        normalized = []
        for col in columns:
            if isinstance(col, tuple):
                col = col[0] if col else ''
            col = str(col).upper().strip()
            col = re.sub(r'\s+', ' ', col)
            # Remove table alias prefix
            col = re.sub(r'^\w+\.', '', col)
            normalized.append(col)
        return normalized

    def _normalize_table_list(self, tables: List) -> List[str]:
        """Normalize table names for comparison."""
        normalized = []
        for table in tables:
            if isinstance(table, tuple):
                table = table[0] if table else ''
            table = str(table).upper().strip()
            normalized.append(table)
        return normalized

    def _normalize_clause(self, clause: str) -> str:
        """Normalize clause for comparison."""
        return re.sub(r'\s+', ' ', clause.upper().strip())

    def _extract_aggregations(self, select_clause: str) -> List[str]:
        """Extract aggregation functions from SELECT clause."""
        pattern = r'\b(COUNT|SUM|AVG|MIN|MAX)\s*\([^)]*\)'
        matches = re.findall(pattern, select_clause, re.IGNORECASE)
        return [m.upper() for m in matches]

    # ==========================================================================
    # Model-Based Detection (for inference)
    # ==========================================================================

    def detect_with_model(
        self,
        question: str,
        schema: str,
        sql: str,
        execution_info: str = "",
    ) -> DetectionResult:
        """
        Detect errors using trained model.

        This is used for inference when gold SQL is not available.
        """
        if self.model is None:
            raise ValueError("Model not loaded. Use detect_with_gold() or load a model.")

        # Build prompt
        prompt = DETECTOR_USER_PROMPT.format(
            question=question,
            schema=schema,
            sql=sql,
            execution_info=execution_info or "No execution information available."
        )

        # Generate response
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=512)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Parse response
        return self._parse_model_response(response)

    def _parse_model_response(self, response: str) -> DetectionResult:
        """Parse model response into DetectionResult."""
        try:
            # Extract JSON from response
            json_match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = response

            data = json.loads(json_str)
            return DetectionResult.from_dict(data)

        except Exception as e:
            return DetectionResult(
                is_correct=True,  # Default to correct if parsing fails
                clause_errors=[],
                confidence=0.5,
                raw_response=response,
            )
