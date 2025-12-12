"""
Evaluation Metrics for DSPy Optimization

Provides SQL-specific metrics for evaluating generated queries.
"""

import dspy
from typing import Any, List, Optional
import sqlparse
import sqlite3
import hashlib
from pathlib import Path


def normalize_sql(sql: str) -> str:
    """
    Normalize SQL for comparison.

    Args:
        sql: Raw SQL string

    Returns:
        Normalized SQL string
    """
    try:
        return sqlparse.format(
            sql,
            keyword_case='upper',
            strip_comments=True,
            reindent=True,
            strip_whitespace=True
        ).strip()
    except:
        return sql.strip()


def check_syntax(sql: str) -> bool:
    """
    Check if SQL has valid syntax.

    Args:
        sql: SQL query string

    Returns:
        True if syntax appears valid
    """
    if not sql or not sql.strip():
        return False

    try:
        parsed = sqlparse.parse(sql)
        if not parsed:
            return False

        # Check if it's a recognizable statement type
        stmt = parsed[0]
        stmt_type = stmt.get_type()

        # SELECT, INSERT, UPDATE, DELETE are valid
        return stmt_type in ('SELECT', 'INSERT', 'UPDATE', 'DELETE', 'UNKNOWN')
    except:
        return False


def execute_sql(
    sql: str,
    db_path: str,
    timeout: float = 30.0,
    fetch_limit: int = 1000
) -> tuple:
    """
    Execute SQL query and return results.

    Args:
        sql: SQL query to execute
        db_path: Path to SQLite database
        timeout: Execution timeout in seconds
        fetch_limit: Maximum rows to fetch

    Returns:
        Tuple of (results, error_message)
        - results: List of tuples if successful, None if error
        - error_message: None if successful, error string if failed
    """
    if not Path(db_path).exists():
        return None, f"Database not found: {db_path}"

    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        cursor = conn.cursor()
        cursor.execute(sql)
        results = cursor.fetchmany(fetch_limit)
        conn.close()
        return results, None
    except sqlite3.Error as e:
        return None, str(e)
    except Exception as e:
        return None, str(e)


def result_hash(results: Optional[List]) -> str:
    """
    Compute hash of query results for comparison.

    Handles result ordering variations by sorting.

    Args:
        results: List of result tuples

    Returns:
        MD5 hash string of results
    """
    if results is None:
        return ""
    if not results:
        return "empty"

    # Sort results for order-independent comparison
    try:
        sorted_results = sorted([str(row) for row in results])
    except:
        sorted_results = [str(row) for row in results]

    return hashlib.md5(str(sorted_results).encode()).hexdigest()


class ExecutionAccuracy:
    """
    DSPy metric based on SQL execution results.

    Compares predicted SQL execution results against ground truth.
    """

    def __init__(
        self,
        db_base_path: str = 'databases',
        timeout: float = 30.0
    ):
        """
        Initialize ExecutionAccuracy metric.

        Args:
            db_base_path: Base path for database files
            timeout: SQL execution timeout
        """
        self.db_base_path = db_base_path
        self.timeout = timeout

    def __call__(self, example: dspy.Example, prediction: Any) -> bool:
        """
        Evaluate prediction against example.

        Args:
            example: DSPy Example with ground truth
            prediction: Model prediction with 'sql' or 'improved_sql' field

        Returns:
            True if execution results match
        """
        # Extract predicted SQL
        pred_sql = self._extract_sql(prediction)
        if not pred_sql:
            return False

        # Check syntax first
        if not check_syntax(pred_sql):
            return False

        # Build database path
        db_id = getattr(example, 'db_id', '')
        db_path = f"{self.db_base_path}/{db_id}/{db_id}.sqlite"

        if not Path(db_path).exists():
            # Try alternative path patterns
            alt_paths = [
                f"{self.db_base_path}/{db_id}.sqlite",
                f"{self.db_base_path}/{db_id}/database.sqlite",
            ]
            db_path = None
            for path in alt_paths:
                if Path(path).exists():
                    db_path = path
                    break

            if not db_path:
                # Can't verify without database
                return False

        # Execute both queries
        pred_results, pred_error = execute_sql(pred_sql, db_path, self.timeout)
        gt_results, gt_error = execute_sql(example.sql, db_path, self.timeout)

        if pred_error or gt_error:
            return False

        # Compare results by hash
        return result_hash(pred_results) == result_hash(gt_results)

    def _extract_sql(self, prediction: Any) -> str:
        """Extract SQL from prediction object."""
        # Try common field names
        for field in ['sql', 'improved_sql', 'query', 'output']:
            sql = getattr(prediction, field, None)
            if sql:
                return sql.strip()

        # Try to extract from string
        if isinstance(prediction, str):
            return prediction.strip()

        return ""


def syntax_accuracy(examples: List, predictions: List) -> float:
    """
    Calculate syntax accuracy across predictions.

    Args:
        examples: List of examples (not used, for API compatibility)
        predictions: List of predictions

    Returns:
        Fraction of predictions with valid syntax
    """
    if not predictions:
        return 0.0

    valid_count = 0
    for pred in predictions:
        sql = ""
        for field in ['sql', 'improved_sql', 'query', 'output']:
            sql = getattr(pred, field, None)
            if sql:
                break

        if sql and check_syntax(sql):
            valid_count += 1

    return valid_count / len(predictions)


def execution_accuracy(
    examples: List[dspy.Example],
    predictions: List,
    db_base_path: str = 'databases'
) -> float:
    """
    Calculate execution accuracy across predictions.

    Args:
        examples: List of DSPy Examples with ground truth
        predictions: List of predictions
        db_base_path: Base path for databases

    Returns:
        Fraction of predictions with matching execution results
    """
    if not predictions or not examples:
        return 0.0

    metric = ExecutionAccuracy(db_base_path)
    correct = sum(1 for ex, pred in zip(examples, predictions) if metric(ex, pred))
    return correct / len(predictions)


class MultiDimensionScore:
    """
    Multi-dimensional scoring metric for V3 Scorer evaluation.

    Evaluates the quality of scoring predictions.
    """

    def __call__(self, example: dspy.Example, prediction: Any) -> float:
        """
        Evaluate multi-dimensional score prediction.

        Checks if the scorer correctly identifies issues.

        Args:
            example: Example with ground truth
            prediction: Scorer output with dimension scores

        Returns:
            Score between 0 and 1
        """
        # If ground truth SQL matches predicted SQL semantically,
        # high scores should be given
        gt_sql = normalize_sql(example.sql)

        # Check if prediction identified correct patterns
        confidence = getattr(prediction, 'confidence', 5)
        issues = getattr(prediction, 'issues', '')

        # Ground truth is always "correct", so high confidence is expected
        # This is a simplified metric - in practice, you'd need negative examples
        if confidence >= 8 and (not issues or issues.lower() == 'none'):
            return 1.0
        elif confidence >= 6:
            return 0.5
        else:
            return 0.0
