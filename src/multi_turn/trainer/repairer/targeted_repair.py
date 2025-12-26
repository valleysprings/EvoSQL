"""
Targeted SQL Repairer

Repairs SQL queries by fixing only the identified errors.
Supports both rule-based repair (simple cases) and model-based repair.
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from ..detector.data_gen.error_types import (
    ClauseType, ErrorType, ClauseError, DetectionResult,
    classify_error_severity
)
from utils.parser.sql import SQLParser
from .repair_prompt import build_repair_prompt, build_multi_error_prompt, REPAIR_SYSTEM_PROMPT


@dataclass
class RepairResult:
    """Result of a repair attempt."""
    original_sql: str
    repaired_sql: str
    success: bool
    errors_fixed: List[ClauseError]
    errors_remaining: List[ClauseError]
    repair_log: List[str]


class TargetedRepairer:
    """
    Repairs SQL queries based on detected clause-level errors.

    Supports:
    1. Rule-based repair for simple, deterministic fixes
    2. Model-based repair for complex cases
    3. Iterative repair for multiple errors
    """

    def __init__(
        self,
        model=None,
        tokenizer=None,
        max_repair_attempts: int = 3,
        use_rule_based: bool = True,
    ):
        """
        Initialize repairer.

        Args:
            model: Trained repair model (optional)
            tokenizer: Tokenizer for the model
            max_repair_attempts: Maximum repair iterations
            use_rule_based: Whether to try rule-based repairs first
        """
        self.model = model
        self.tokenizer = tokenizer
        self.max_repair_attempts = max_repair_attempts
        self.use_rule_based = use_rule_based
        self.parser = SQLParser()

    def repair(
        self,
        question: str,
        schema: str,
        sql: str,
        detection_result: DetectionResult,
        db_path: str = None,
    ) -> RepairResult:
        """
        Repair SQL based on detected errors.

        Args:
            question: Natural language question
            schema: Database schema
            sql: SQL to repair
            detection_result: Detection result with errors
            db_path: Optional database path for verification

        Returns:
            RepairResult with repaired SQL
        """
        if detection_result.is_correct:
            return RepairResult(
                original_sql=sql,
                repaired_sql=sql,
                success=True,
                errors_fixed=[],
                errors_remaining=[],
                repair_log=["No errors detected, no repair needed."]
            )

        repair_log = []
        current_sql = sql
        errors_fixed = []
        errors_remaining = list(detection_result.clause_errors)

        # Sort errors by severity (fix critical errors first)
        errors_remaining.sort(
            key=lambda e: {'critical': 0, 'major': 1, 'minor': 2}.get(
                classify_error_severity(e.error_type), 3
            )
        )

        for attempt in range(self.max_repair_attempts):
            if not errors_remaining:
                break

            repair_log.append(f"=== Repair attempt {attempt + 1} ===")

            # Try rule-based repair first
            if self.use_rule_based:
                for error in errors_remaining[:]:
                    rule_repair = self._try_rule_based_repair(current_sql, error)
                    if rule_repair:
                        current_sql = rule_repair
                        errors_fixed.append(error)
                        errors_remaining.remove(error)
                        repair_log.append(f"Rule-based fix for {error.clause.value}: {error.error_type.value}")

            # If still have errors and model is available, use model
            if errors_remaining and self.model is not None:
                model_repair = self._model_based_repair(
                    question, schema, current_sql, errors_remaining
                )
                if model_repair and model_repair != current_sql:
                    current_sql = model_repair
                    # Mark all remaining as potentially fixed (need re-detection)
                    errors_fixed.extend(errors_remaining)
                    errors_remaining = []
                    repair_log.append("Model-based repair applied")

        return RepairResult(
            original_sql=sql,
            repaired_sql=current_sql,
            success=len(errors_remaining) == 0,
            errors_fixed=errors_fixed,
            errors_remaining=errors_remaining,
            repair_log=repair_log,
        )

    # ==========================================================================
    # Rule-Based Repairs
    # ==========================================================================

    def _try_rule_based_repair(self, sql: str, error: ClauseError) -> Optional[str]:
        """
        Try to apply a rule-based repair for simple cases.

        Returns repaired SQL if successful, None otherwise.
        """
        repair_methods = {
            ErrorType.WHERE_WRONG_OPERATOR: self._fix_operator,
            ErrorType.SELECT_MISSING_DISTINCT: self._add_distinct,
            ErrorType.SELECT_EXTRA_DISTINCT: self._remove_distinct,
            ErrorType.ORDER_BY_WRONG_DIRECTION: self._fix_order_direction,
            ErrorType.LIMIT_WRONG_VALUE: self._fix_limit,
            ErrorType.WHERE_WRONG_VALUE: self._fix_where_value,
        }

        method = repair_methods.get(error.error_type)
        if method:
            try:
                return method(sql, error)
            except Exception:
                return None

        return None

    def _fix_operator(self, sql: str, error: ClauseError) -> Optional[str]:
        """Fix comparison operator in WHERE clause."""
        if not error.original or not error.suggested:
            return None

        # Extract the operator from original and suggested
        original_op = self._extract_operator(error.original)
        suggested_op = self._extract_operator(error.suggested)

        if original_op and suggested_op:
            # Replace operator in SQL
            # Be careful to only replace in the right context
            pattern = re.escape(error.original)
            replacement = error.suggested
            return re.sub(pattern, replacement, sql, count=1, flags=re.IGNORECASE)

        return None

    def _extract_operator(self, condition: str) -> Optional[str]:
        """Extract comparison operator from condition."""
        operators = ['>=', '<=', '!=', '<>', '=', '>', '<', 'LIKE', 'IN', 'NOT IN', 'BETWEEN']
        for op in operators:
            if op in condition.upper():
                return op
        return None

    def _add_distinct(self, sql: str, error: ClauseError) -> str:
        """Add DISTINCT to SELECT."""
        return re.sub(
            r'\bSELECT\s+',
            'SELECT DISTINCT ',
            sql,
            count=1,
            flags=re.IGNORECASE
        )

    def _remove_distinct(self, sql: str, error: ClauseError) -> str:
        """Remove DISTINCT from SELECT."""
        return re.sub(
            r'\bSELECT\s+DISTINCT\s+',
            'SELECT ',
            sql,
            count=1,
            flags=re.IGNORECASE
        )

    def _fix_order_direction(self, sql: str, error: ClauseError) -> Optional[str]:
        """Fix ORDER BY direction (ASC/DESC)."""
        if 'DESC' in sql.upper() and 'ASC' in error.suggested.upper():
            return re.sub(r'\bDESC\b', 'ASC', sql, flags=re.IGNORECASE)
        elif 'ASC' in sql.upper() and 'DESC' in error.suggested.upper():
            return re.sub(r'\bASC\b', 'DESC', sql, flags=re.IGNORECASE)
        elif 'DESC' not in sql.upper() and 'DESC' in error.suggested.upper():
            # Add DESC at the end of ORDER BY
            return re.sub(
                r'(ORDER\s+BY\s+\S+)',
                r'\1 DESC',
                sql,
                flags=re.IGNORECASE
            )
        return None

    def _fix_limit(self, sql: str, error: ClauseError) -> Optional[str]:
        """Fix LIMIT value."""
        if error.suggested:
            suggested_limit = re.search(r'\d+', error.suggested)
            if suggested_limit:
                return re.sub(
                    r'\bLIMIT\s+\d+',
                    f'LIMIT {suggested_limit.group()}',
                    sql,
                    flags=re.IGNORECASE
                )
        return None

    def _fix_where_value(self, sql: str, error: ClauseError) -> Optional[str]:
        """Fix string value in WHERE clause."""
        if error.original and error.suggested:
            # Extract values
            orig_values = re.findall(r"'([^']*)'", error.original)
            sugg_values = re.findall(r"'([^']*)'", error.suggested)

            if len(orig_values) == 1 and len(sugg_values) == 1:
                return sql.replace(f"'{orig_values[0]}'", f"'{sugg_values[0]}'")

        return None

    # ==========================================================================
    # Model-Based Repair
    # ==========================================================================

    def _model_based_repair(
        self,
        question: str,
        schema: str,
        sql: str,
        errors: List[ClauseError],
    ) -> Optional[str]:
        """
        Use trained model to repair SQL.
        """
        if self.model is None:
            return None

        # Build prompt
        if len(errors) == 1:
            detection_result = DetectionResult(
                is_correct=False,
                clause_errors=errors,
            )
            prompt = build_repair_prompt(question, schema, sql, detection_result)
        else:
            prompt = build_multi_error_prompt(question, schema, sql, errors)

        # Generate
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.3,
                do_sample=True,
            )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract SQL from response
            return self._extract_sql(response)
        except Exception as e:
            return None

    def _extract_sql(self, response: str) -> Optional[str]:
        """Extract SQL from model response."""
        # Try to find SQL in code blocks
        sql_match = re.search(r'```sql\s*(.*?)\s*```', response, re.DOTALL | re.IGNORECASE)
        if sql_match:
            return sql_match.group(1).strip()

        # Try to find SQL in generic code blocks
        code_match = re.search(r'```\s*(.*?)\s*```', response, re.DOTALL)
        if code_match:
            return code_match.group(1).strip()

        # Look for SELECT statement
        select_match = re.search(r'(SELECT\s+.*?)(;|$)', response, re.DOTALL | re.IGNORECASE)
        if select_match:
            return select_match.group(1).strip()

        return None

    # ==========================================================================
    # Batch Repair
    # ==========================================================================

    def repair_batch(
        self,
        problems: List[Dict],
        detection_results: List[DetectionResult],
    ) -> List[RepairResult]:
        """
        Repair a batch of SQL queries.

        Args:
            problems: List of problem dicts with 'question', 'schema', 'sql'
            detection_results: Corresponding detection results

        Returns:
            List of repair results
        """
        results = []
        for problem, detection in zip(problems, detection_results):
            result = self.repair(
                question=problem['question'],
                schema=problem.get('schema', ''),
                sql=problem['sql'],
                detection_result=detection,
            )
            results.append(result)
        return results

    # ==========================================================================
    # Iterative Repair with Re-detection
    # ==========================================================================

    def repair_with_verification(
        self,
        question: str,
        schema: str,
        sql: str,
        detector,  # ClauseErrorDetector
        gold_sql: str = None,
        max_iterations: int = 3,
    ) -> Tuple[str, List[str]]:
        """
        Iteratively repair and verify until no errors or max iterations.

        Args:
            question: Natural language question
            schema: Database schema
            sql: Initial SQL
            detector: Error detector for re-verification
            gold_sql: Gold SQL for detection (if available)
            max_iterations: Maximum repair iterations

        Returns:
            (final_sql, repair_history)
        """
        current_sql = sql
        history = [f"Initial: {sql}"]

        for i in range(max_iterations):
            # Detect errors
            if gold_sql:
                detection = detector.detect_with_gold(
                    current_sql, gold_sql, question, schema
                )
            else:
                detection = detector.detect_with_model(
                    question, schema, current_sql
                )

            if detection.is_correct:
                history.append(f"Iteration {i+1}: No errors detected, done.")
                break

            # Repair
            result = self.repair(question, schema, current_sql, detection)

            if result.repaired_sql == current_sql:
                history.append(f"Iteration {i+1}: No changes made, stopping.")
                break

            current_sql = result.repaired_sql
            history.append(f"Iteration {i+1}: Fixed {len(result.errors_fixed)} error(s)")
            history.append(f"  SQL: {current_sql}")

        return current_sql, history
