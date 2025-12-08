"""
SQL Execution Utilities.

Provides common functions for SQL extraction and execution.
"""

import re
import sqlite3
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor
from func_timeout import func_timeout, FunctionTimedOut


def extract_sql_from_response(response: str) -> str:
    """
    Extract SQL query from model response.

    Tries multiple patterns in order:
    1. SQL code block (```sql ... ```)
    2. Generic code block (``` ... ```)
    3. Answer tags (<answer> ... </answer>)
    4. Raw SELECT statement with FROM clause (to avoid matching natural language)

    Args:
        response: Model response text

    Returns:
        Extracted SQL query string
    """
    if not response:
        return ""

    # Try to find SQL in sql code block
    pattern = r"```sql\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Try to find SQL in generic code block
    pattern = r"```\s*(SELECT\s+.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Try to find SQL in answer tags
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        # Remove ```sql``` if present inside answer tags
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\s*```", "", sql)
        # Check if this looks like valid SQL
        if re.search(r'\bSELECT\b.*\bFROM\b', sql, re.IGNORECASE | re.DOTALL):
            return sql.strip()
        # Might be just explanation, continue to fallback

    # Fallback: try to find SELECT statement with FROM clause
    # This pattern requires SELECT ... FROM to avoid matching natural language like
    # "Select from the frpm table" or "Select only the column"
    pattern = r"(SELECT\s+(?:DISTINCT\s+)?(?:\*|[\w\s,`'\[\]().*]+)\s+FROM\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        # Validate it looks like proper SQL (has actual column/table references)
        # Reject if it looks like natural language (has numbered steps, bullet points, etc.)
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    # Last resort: try to find any SELECT ... FROM pattern
    pattern = r"(SELECT\s+.+?\s+FROM\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        # Reject natural language patterns
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    # If nothing found, return empty string rather than natural language
    return ""


def execute_sql_check(db_path: str, sql: str, timeout: float = 30.0) -> Dict[str, Any]:
    """
    Execute SQL and check syntax + result (without comparing to gold).

    Args:
        db_path: Path to SQLite database file
        sql: SQL query to execute
        timeout: Execution timeout in seconds

    Returns:
        Dict with keys:
            - sql: original SQL
            - syntax_valid: bool
            - has_result: bool
            - num_rows: int (if has_result)
            - result_hash: hash of results for consistency check
            - error_msg: str (if syntax error)
            - timeout: bool
    """
    result = {
        'sql': sql,
        'syntax_valid': False,
        'has_result': False,
        'num_rows': 0,
        'result_hash': None,
        'result': None,  # Store actual execution result for direct comparison
        'error_msg': None,
        'timeout': False,
    }

    if not sql or not sql.strip():
        result['error_msg'] = 'Empty SQL'
        return result

    def _execute():
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        try:
            cursor.execute(sql)
            rows = cursor.fetchall()
            return rows
        finally:
            conn.close()

    try:
        rows = func_timeout(timeout, _execute)
        result['syntax_valid'] = True
        result['has_result'] = len(rows) > 0
        result['num_rows'] = len(rows)
        # Store sorted result for direct comparison (JSON serializable)
        # Convert to list of lists for JSON compatibility
        # Use sort key that handles None values (Python 3 can't compare None with other types)
        def sort_key(row):
            return tuple((0, v) if v is not None else (1, '') for v in row)
        sorted_rows = sorted([list(row) for row in rows], key=sort_key) if rows else []
        result['result'] = sorted_rows
        # Keep hash for backward compatibility and quick consistency check
        result['result_hash'] = hash(str(sorted_rows)) if rows else 0
    except FunctionTimedOut:
        result['timeout'] = True
        result['error_msg'] = 'Execution timeout'
    except Exception as e:
        result['error_msg'] = str(e)

    return result


def execute_candidates_parallel(
    candidates: List[str],
    db_path: str,
    timeout: float = 30.0,
    num_workers: int = 32
) -> List[Dict[str, Any]]:
    """
    Execute multiple SQL candidates in parallel.

    Args:
        candidates: List of SQL candidate strings (raw responses)
        db_path: Path to SQLite database
        timeout: Per-query timeout in seconds
        num_workers: Number of parallel workers

    Returns:
        List of execution result dicts
    """
    results = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(execute_sql_check, db_path, extract_sql_from_response(cand), timeout)
            for cand in candidates
        ]
        for future in futures:
            results.append(future.result())

    return results


def get_exec_status_string(exec_info: Dict[str, Any]) -> str:
    """
    Convert execution info to human-readable string.

    Args:
        exec_info: Execution result dict from execute_sql_check

    Returns:
        Human-readable status string
    """
    if not exec_info:
        return "NOT EXECUTED"
    if exec_info.get('timeout'):
        return "TIMEOUT"
    elif not exec_info.get('syntax_valid'):
        error_msg = exec_info.get('error_msg', 'unknown')[:50]
        return f"SYNTAX ERROR: {error_msg}"
    elif exec_info.get('has_result'):
        return f"OK, {exec_info.get('num_rows', '?')} rows returned"
    else:
        return "OK, empty result"
