"""
Unified SQL execution and evaluation utilities.

This module provides:
- execute_sql: Execute single SQL query
- execute_sqls_parallel: Batch parallel execution
- execute_sql_check: Execute SQL and return detailed result dict (for self-evolve)
- execute_candidates_parallel: Batch execution for candidates (for self-evolve)
- compare_results: Compare execution results (unified interface)
- eval_exec_match: Evaluate if pred SQL matches gold SQL (for reward)
- major_voting: Multi-candidate voting
- pass_at_k_evaluation: Pass@K metric computation

Design principle:
- Eval and Reward use the SAME comparison logic (consistency)
- Default: fast comparison (frozenset equality)
- Optional: precise comparison (column permutation) via permute_columns=True

Logger support:
- ExecutionLogger: Optional logging for SQL execution results
- Use set_exec_logger() to enable logging
"""

import os
import re
import json
import sqlite3
import sys
import time
import random
import asyncio
import multiprocessing as mp
import hashlib
from typing import Tuple, Any, List, Set, Optional, Dict, TYPE_CHECKING
from itertools import product
from collections import defaultdict

try:
    from func_timeout import func_timeout, FunctionTimedOut
except ImportError:  # pragma: no cover - dependency may be absent in lightweight envs
    FunctionTimedOut = TimeoutError

    def func_timeout(timeout: float, func, args=(), kwargs=None):
        del timeout
        if kwargs is None:
            kwargs = {}
        return func(*args, **kwargs)

# Import from centralized parsing module
from utils.parser.llm import extract_sql_from_response

# Type hint for ExecutionLogger (avoid circular import)
if TYPE_CHECKING:
    from utils.logger import ExecutionLogger

random.seed(42)

# ==============================================================================
# Configuration Constants
# ==============================================================================
DEFAULT_NUM_WORKERS = 32      # Default parallel workers for SQL execution
DEFAULT_TIMEOUT = 30          # Default timeout per SQL query (seconds)

# Global for multiprocessing callback
_execution_results = None

# Global ExecutionLogger instance (optional)
_exec_logger: Optional["ExecutionLogger"] = None


def _canonical_result_rows(rows: Any, order_matters: bool = False) -> Any:
    """Normalize full SQL result rows before hashing.

    The default hash mirrors the final strict execution-match evaluator:
    row order is ignored, column order is preserved, and duplicate rows are
    collapsed through set-style result comparison. ``order_matters=True`` keeps
    the original row sequence for diagnostics.
    """
    normalized = _json_safe(rows)
    if order_matters or not isinstance(normalized, list):
        return normalized
    unique_rows = {}
    for row in normalized:
        key = json.dumps(row, ensure_ascii=False, separators=(',', ':'), default=str)
        unique_rows.setdefault(key, row)
    return sorted(
        unique_rows.values(),
        key=lambda row: json.dumps(row, ensure_ascii=False, separators=(',', ':'), default=str),
    )


def stable_result_hash(rows: Any, order_matters: bool = False) -> int:
    """Return a deterministic hash for a full SQL execution result."""
    payload = json.dumps(
        _canonical_result_rows(rows, order_matters=order_matters),
        ensure_ascii=False,
        separators=(',', ':'),
        default=str,
    )
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]
    return int(digest, 16)


def build_metric_k_values(sampling_num: Optional[int]) -> List[int]:
    """Build metric K values as descending halving steps down to 4."""
    if sampling_num is None or sampling_num <= 0:
        return [16, 8, 4]

    values = []
    current = sampling_num
    while current >= 4:
        values.append(current)
        if current == 4:
            break
        current //= 2

    if not values:
        values.append(sampling_num)

    deduped = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


def _group_exec_results_by_equivalence(
    exec_results: List[Dict[str, Any]],
    permute_columns: bool = False,
) -> List[Dict[str, Any]]:
    """Group valid execution results by semantic equivalence instead of string form."""
    groups: List[Dict[str, Any]] = []
    for res in exec_results:
        if not res.get("valid", False):
            continue

        query_result = res.get("query_result")
        matched_group = None
        for group in groups:
            if compare_results(
                query_result,
                group["result"],
                permute_columns=permute_columns,
            ):
                matched_group = group
                break

        if matched_group is None:
            groups.append({
                "votes": 1,
                "result": query_result,
                "sql": res.get("sql"),
            })
        else:
            matched_group["votes"] += 1

    return groups


def get_metrics_for_mode(results: Dict[str, Any], mode: str = "strict") -> Dict[str, Any]:
    """Get metrics for a specific evaluation mode with backward compatibility."""
    if "metrics_by_mode" in results:
        return results["metrics_by_mode"].get(mode, {})
    return results


def _compute_all_metrics_variant(
    per_question_exec_results: List[List[Dict[str, Any]]],
    gold_exec_results: List[Dict[str, Any]],
    per_question_counts: List[int],
    num_questions: int,
    sampling_num: Optional[int],
    permute_columns: bool = False,
) -> Dict[str, Any]:
    """Compute greedy / avg@k / major voting / pass@k for one comparison mode."""
    per_question_correctness = []
    for q_idx in range(num_questions):
        gold_result = gold_exec_results[q_idx].get("query_result") if gold_exec_results[q_idx].get("valid") else None
        pred_results_q = per_question_exec_results[q_idx]
        correctness_list = []
        for pred_res in pred_results_q:
            if pred_res.get("valid") and gold_result is not None:
                is_correct = compare_results(
                    pred_res.get("query_result"),
                    gold_result,
                    permute_columns=permute_columns,
                )
            else:
                is_correct = False
            correctness_list.append(is_correct)
        per_question_correctness.append(correctness_list)

    metrics = {
        "per_question_correctness": per_question_correctness,
    }

    greedy_correct = sum(
        1 for q_idx in range(num_questions)
        if per_question_correctness[q_idx] and per_question_correctness[q_idx][0]
    )
    metrics["greedy"] = greedy_correct / num_questions if num_questions > 0 else 0.0

    metric_ks = build_metric_k_values(sampling_num)

    for k_val in metric_ks:
        per_question_avg = 0.0
        for q_idx in range(num_questions):
            actual_k = min(k_val, per_question_counts[q_idx])
            if actual_k <= 0:
                continue
            k_correctness = per_question_correctness[q_idx][:actual_k]
            per_question_avg += sum(1 for ok in k_correctness if ok) / actual_k

        metrics[f"avg_at_{k_val}"] = per_question_avg / num_questions if num_questions > 0 else 0.0

    for k_val in metric_ks:
        correct_count = 0
        for q_idx in range(num_questions):
            actual_k = min(k_val, per_question_counts[q_idx])
            if actual_k <= 0:
                continue
            k_correctness = per_question_correctness[q_idx][:actual_k]
            if len(k_correctness) == actual_k and all(k_correctness):
                correct_count += 1

        metrics[f"all_at_{k_val}"] = correct_count / num_questions if num_questions > 0 else 0.0

    for k_val in metric_ks:
        correct_count = 0
        for q_idx in range(num_questions):
            actual_k = min(k_val, per_question_counts[q_idx])
            exec_results = per_question_exec_results[q_idx][:actual_k]
            valid_results = [res for res in exec_results if res.get("valid", False)]

            if not valid_results:
                mj_result = None
            else:
                voting_groups = _group_exec_results_by_equivalence(
                    valid_results,
                    permute_columns=permute_columns,
                )
                best = max(voting_groups, key=lambda x: x["votes"])
                mj_result = best["result"]

            gold_result = gold_exec_results[q_idx].get("query_result") if gold_exec_results[q_idx].get("valid") else None
            if mj_result is not None and gold_result is not None:
                if compare_results(mj_result, gold_result, permute_columns=permute_columns):
                    correct_count += 1

        metrics[f"major_voting_{k_val}"] = correct_count / num_questions if num_questions > 0 else 0.0

    pass_ks = [1] + [k for k in metric_ks if k != 1]
    for k_val in pass_ks:
        passed_count = 0
        for q_idx in range(num_questions):
            actual_k = min(k_val, per_question_counts[q_idx])
            k_correctness = per_question_correctness[q_idx][:actual_k]
            if any(k_correctness):
                passed_count += 1

        metrics[f"pass_at_{k_val}"] = passed_count / num_questions if num_questions > 0 else 0.0

    return metrics


def set_exec_logger(logger: "ExecutionLogger"):
    """Set global ExecutionLogger for SQL execution logging."""
    global _exec_logger
    _exec_logger = logger


def get_exec_logger() -> Optional["ExecutionLogger"]:
    """Get global ExecutionLogger instance."""
    return _exec_logger


def _log_execution(
    problem_idx: int,
    sql: str,
    result: Dict[str, Any],
    db_path: str = "",
    db_id: str = "",
    iteration: int = 0,
    source: str = "unknown",
    execution_time: float = 0.0,
):
    """Log SQL execution result if logger is set."""
    logger = get_exec_logger()
    if logger is None:
        return

    # Convert result dict to exec_info format expected by CriticLogger
    exec_info = {
        'syntax_valid': result.get('syntax_valid', False),
        'has_result': result.get('has_result', False),
        'timeout': result.get('timeout', False),
        'row_count': result.get('num_rows', 0),
        'execution_time': execution_time,
        'error_message': result.get('error_msg'),
        'result_hash': str(result.get('result_hash', '')),
        'result_hash_ordered': str(result.get('result_hash_ordered', '')),
        'result_hash_basis': result.get('result_hash_basis'),
    }

    logger.log_execution(
        problem_idx=problem_idx,
        sql=sql,
        exec_info=exec_info,
        db_path=db_path,
        db_id=db_id,
        iteration=iteration,
        source=source,
    )


# ==============================================================================
# Core Execution Functions
# ==============================================================================

def execute_sql(data_idx, db_file, sql):
    """Execute SQL and return result as frozenset for comparison."""
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(sql)
        execution_res = cursor.fetchall()
        execution_res = frozenset(execution_res)
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, execution_res, 1
    except:
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, None, 0


def execute_sql_wrapper(data_idx, db_file, sql, timeout=DEFAULT_TIMEOUT):
    """Execute SQL with timeout."""
    try:
        res = func_timeout(timeout, execute_sql, args=(data_idx, db_file, sql))
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        res = (data_idx, db_file, sql, None, 0)
    except Exception as e:
        res = (data_idx, db_file, sql, None, 0)
    return res


def execute_sql_simple(db_path: str, sql: str, timeout: int = 30) -> Tuple[str, Any]:
    """
    Simple SQL execution for single query.

    Returns:
        ('result', result_list) on success
        ('exception', error) on failure
    """
    sql = _replace_cur_year(sql)
    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = lambda b: b.decode(errors="ignore")
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        cursor.close()
        conn.close()
        return "result", result
    except Exception as e:
        return "exception", e


def _replace_cur_year(query: str) -> str:
    """Replace YEAR(CURDATE()) with 2020 for compatibility."""
    return re.sub(
        r"YEAR\s*\(\s*CURDATE\s*\(\s*\)\s*\)\s*", "2020", query, flags=re.IGNORECASE
    )


def _postprocess_sql(query: str) -> str:
    """Postprocess SQL to fix common formatting issues."""
    query = query.replace('> =', '>=').replace('< =', '<=').replace('! =', '!=')
    return query


# ==============================================================================
# Result Comparison Functions (Unified Interface)
# ==============================================================================

def compare_results(pred_result, gold_result, permute_columns: bool = False,
                   order_matters: bool = False) -> bool:
    """
    Compare two SQL execution results.

    This is the UNIFIED comparison interface used by both eval and reward.

    Args:
        pred_result: Predicted SQL execution result (frozenset or list of tuples)
        gold_result: Gold SQL execution result
        permute_columns: If True, try column permutations (slower but handles
                        SELECT a,b vs SELECT b,a). Default False for speed.
        order_matters: If True, row order matters (for ORDER BY queries)

    Returns:
        True if results are equivalent, False otherwise
    """
    if pred_result is None or gold_result is None:
        return False

    # Convert to list of tuples for comparison
    pred_list = list(pred_result) if isinstance(pred_result, frozenset) else pred_result
    gold_list = list(gold_result) if isinstance(gold_result, frozenset) else gold_result

    if not permute_columns:
        # Fast comparison: direct equality
        if order_matters:
            return pred_list == gold_list
        else:
            return set(pred_list) == set(gold_list) and len(pred_list) == len(gold_list)
    else:
        # Fast column-order-insensitive comparison. This intentionally avoids
        # enumerating column permutations, which can explode on wide results.
        return _result_eq_column_unordered_fast(gold_list, pred_list, order_matters)


def _result_eq_with_permutation(result1: List[Tuple], result2: List[Tuple],
                                 order_matters: bool) -> bool:
    """
    Check if two results are equivalent, trying column permutations.

    This handles cases like:
    - SELECT name, age FROM t  -> [('Alice', 25)]
    - SELECT age, name FROM t  -> [(25, 'Alice')]
    These should be considered equivalent.
    """
    if len(result1) == 0 and len(result2) == 0:
        return True

    if len(result1) != len(result2):
        return False

    if len(result1[0]) != len(result2[0]):
        return False

    num_cols = len(result1[0])

    # Quick rejection: unorder each row and compare
    if not _quick_rej(result1, result2, order_matters):
        return False

    # Try column permutations
    tab1_sets_by_columns = [{row[i] for row in result1} for i in range(num_cols)]

    for perm in _get_constraint_permutation(tab1_sets_by_columns, result2):
        if len(perm) != len(set(perm)):
            continue
        if num_cols == 1:
            result2_perm = result2
        else:
            result2_perm = [_permute_tuple(element, perm) for element in result2]

        if order_matters:
            if result1 == result2_perm:
                return True
        else:
            if set(result1) == set(result2_perm) and _multiset_eq(result1, result2_perm):
                return True

    return False


def _result_eq_column_unordered_fast(result1: List[Tuple], result2: List[Tuple],
                                     order_matters: bool) -> bool:
    """Compare results after sorting values within each row once."""
    if len(result1) != len(result2):
        return False

    normalized1 = [_unorder_row(row) for row in result1]
    normalized2 = [_unorder_row(row) for row in result2]

    if order_matters:
        return normalized1 == normalized2

    return set(normalized1) == set(normalized2) and len(normalized1) == len(normalized2)


def _permute_tuple(element: Tuple, perm: Tuple) -> Tuple:
    """Permute tuple elements according to permutation."""
    return tuple([element[i] for i in perm])


def _unorder_row(row: Tuple) -> Tuple:
    """Sort row elements for comparison."""
    return tuple(sorted(row, key=lambda x: str(x) + str(type(x))))


def _quick_rej(result1: List[Tuple], result2: List[Tuple], order_matters: bool) -> bool:
    """Quick rejection test using unordered rows."""
    s1 = [_unorder_row(row) for row in result1]
    s2 = [_unorder_row(row) for row in result2]
    if order_matters:
        return s1 == s2
    else:
        return set(s1) == set(s2)


def _multiset_eq(l1: List, l2: List) -> bool:
    """Check if two lists are equal as multisets."""
    if len(l1) != len(l2):
        return False
    d = defaultdict(int)
    for e in l1:
        d[e] = d[e] + 1
    for e in l2:
        d[e] = d[e] - 1
        if d[e] < 0:
            return False
    return True


def _get_constraint_permutation(tab1_sets_by_columns: List[Set], result2: List[Tuple]):
    """Get constrained column permutations to try."""
    num_cols = len(result2[0])
    perm_constraints = [{i for i in range(num_cols)} for _ in range(num_cols)]
    if num_cols <= 3:
        return product(*perm_constraints)

    # Sample 20 rows to constrain permutation space
    for _ in range(20):
        random_tab2_row = random.choice(result2)
        for tab1_col in range(num_cols):
            for tab2_col in set(perm_constraints[tab1_col]):
                if random_tab2_row[tab2_col] not in tab1_sets_by_columns[tab1_col]:
                    perm_constraints[tab1_col].remove(tab2_col)

    return product(*perm_constraints)


# ==============================================================================
# Evaluation Functions
# ==============================================================================

def eval_exec_match(db: str, pred_sql: str, gold_sql: str,
                   plug_value: bool = False,
                   keep_distinct: bool = True,
                   permute_columns: bool = False,
                   progress_bar_for_each_datapoint: bool = False,
                   timeout: int = 30) -> str:
    """
    Evaluate if predicted SQL matches gold SQL by execution.

    This is the main interface for reward computation.
    Uses the same comparison logic as evaluation for consistency.

    Args:
        db: Database file path
        pred_sql: Predicted SQL query
        gold_sql: Gold SQL query
        plug_value: If True, try plugging gold values into pred (slower)
        keep_distinct: If True, keep DISTINCT keyword
        permute_columns: If True, try column permutations (slower)
        progress_bar_for_each_datapoint: Unused, kept for compatibility
        timeout: Execution timeout in seconds

    Returns:
        'Match': Results are equivalent
        'Mismatch': Results differ
        'Unexecutable': Pred SQL failed to execute
        'Gold Error': Gold SQL failed to execute
    """
    # Postprocess
    pred_sql = _postprocess_sql(pred_sql)
    gold_sql = _postprocess_sql(gold_sql)

    if not keep_distinct:
        pred_sql = _remove_distinct(pred_sql)
        gold_sql = _remove_distinct(gold_sql)

    # Check if order matters (has ORDER BY)
    order_matters = 'order by' in gold_sql.lower()

    # Execute gold SQL
    g_flag, g_result = execute_sql_simple(db, gold_sql, timeout)
    if g_flag == 'exception':
        return 'Gold Error'

    # Execute pred SQL
    p_flag, p_result = execute_sql_simple(db, pred_sql, timeout)
    if p_flag == 'exception':
        return 'Unexecutable'

    # Compare results using unified interface
    if compare_results(p_result, g_result,
                      permute_columns=permute_columns,
                      order_matters=order_matters):
        return 'Match'
    else:
        return 'Mismatch'


def _remove_distinct(sql: str) -> str:
    """Remove DISTINCT keyword from SQL."""
    import sqlparse
    toks = [t.value for t in list(sqlparse.parse(sql)[0].flatten())]
    return ''.join([t for t in toks if t.lower() != 'distinct'])


# ==============================================================================
# Batch Execution Functions
# ==============================================================================

def _execute_callback(result):
    """Callback for parallel execution."""
    global _execution_results
    data_idx, db_file, sql, query_result, valid = result
    _execution_results.append({
        "data_idx": data_idx,
        "db_file": db_file,
        "sql": sql,
        "query_result": query_result,
        "valid": valid
    })


def execute_sqls_parallel(db_files, sqls, num_cpus=DEFAULT_NUM_WORKERS, timeout=DEFAULT_TIMEOUT):
    """Execute multiple SQLs in parallel."""
    global _execution_results
    _execution_results = []

    pool = mp.Pool(processes=num_cpus)
    for data_idx, (db_file, sql) in enumerate(zip(db_files, sqls)):
        pool.apply_async(
            execute_sql_wrapper,
            args=(data_idx, db_file, sql, timeout),
            callback=_execute_callback
        )
    pool.close()
    pool.join()

    return sorted(_execution_results, key=lambda x: x['data_idx'])


# ==============================================================================
# Aggregation Methods
# ==============================================================================

def major_voting(db_files, pred_sqls_list, sampling_num, num_cpus=DEFAULT_NUM_WORKERS, timeout=DEFAULT_TIMEOUT):
    """
    Perform major voting on multiple SQL candidates per question.

    Args:
        db_files: List of database file paths (one per question)
        pred_sqls_list: List of lists, each containing N candidate SQLs
        sampling_num: Number of candidates to consider (N)
        num_cpus: Number of parallel workers
        timeout: Execution timeout per SQL

    Returns:
        List of (best_sql, exec_result) tuples
    """
    # Flatten for parallel execution
    flat_db_files = []
    flat_sqls = []
    for db_file, sqls in zip(db_files, pred_sqls_list):
        for sql in sqls[:sampling_num]:
            flat_db_files.append(db_file)
            flat_sqls.append(sql)

    # Execute all SQLs
    results = execute_sqls_parallel(flat_db_files, flat_sqls, num_cpus, timeout)

    # Group results by question and vote
    mj_results = []
    for q_idx in range(len(pred_sqls_list)):
        start = q_idx * sampling_num
        end = min(start + sampling_num, len(results))
        q_results = results[start:end]

        voting_groups = _group_exec_results_by_equivalence(q_results, permute_columns=False)

        if voting_groups:
            best = max(voting_groups, key=lambda x: x['votes'])
            mj_results.append((best['sql'], best['result']))
        elif q_results:
            # Fallback to first candidate
            mj_results.append((q_results[0]['sql'], q_results[0]['query_result']))
        else:
            mj_results.append(("Error SQL", None))

    return mj_results


def pass_at_k_evaluation(db_files, pred_sqls_list, gold_sqls, k,
                         num_cpus=DEFAULT_NUM_WORKERS, timeout=DEFAULT_TIMEOUT, permute_columns=False):
    """
    Compute pass@k metric.

    Args:
        db_files: List of database file paths
        pred_sqls_list: List of lists of candidate SQLs
        gold_sqls: List of gold SQL queries
        k: Number of candidates to consider
        num_cpus: Number of parallel workers
        timeout: Execution timeout
        permute_columns: If True, use precise comparison

    Returns:
        pass@k accuracy (float)
    """
    # Execute gold SQLs
    gold_results = execute_sqls_parallel(db_files, gold_sqls, num_cpus, timeout)

    # Flatten pred SQLs for parallel execution
    flat_db_files = []
    flat_sqls = []
    for db_file, sqls in zip(db_files, pred_sqls_list):
        for sql in sqls[:k]:
            flat_db_files.append(db_file)
            flat_sqls.append(sql)

    pred_results = execute_sqls_parallel(flat_db_files, flat_sqls, num_cpus, timeout)

    # Check if any candidate matches gold
    correct = 0
    for q_idx, gold_res in enumerate(gold_results):
        start = q_idx * k
        end = min(start + k, len(pred_results))
        q_preds = pred_results[start:end]

        gold_result = gold_res['query_result']
        for pred_res in q_preds:
            if pred_res['valid'] and compare_results(
                pred_res['query_result'], gold_result,
                permute_columns=permute_columns
            ):
                correct += 1
                break

    return correct / len(gold_results) if gold_results else 0.0


# ==============================================================================
# Self-Evolve Execution Functions (for intermediate iterations)
# ==============================================================================

def execute_sql_check(
    db_path: str,
    sql: str,
    timeout: float = DEFAULT_TIMEOUT,
    problem_idx: int = -1,
    db_id: str = "",
    iteration: int = 0,
    source: str = "unknown",
) -> Dict[str, Any]:
    """
    Execute SQL and check syntax + result (without comparing to gold).

    Used by self-evolve for intermediate iteration checks.

    Args:
        db_path: Path to SQLite database file
        sql: SQL query to execute
        timeout: Execution timeout in seconds
        problem_idx: Index of the problem (for logging)
        db_id: Database ID (for logging)
        iteration: Current iteration (for logging)
        source: Source of the SQL (for logging)

    Returns:
        Dict with keys:
            - sql: original SQL
            - syntax_valid: bool
            - has_result: bool
            - num_rows: int (if has_result)
            - result_hash: hash of results for consistency check
            - result: actual execution result
            - error_msg: str (if syntax error)
            - timeout: bool
    """
    start_time = time.time()

    result = {
        'sql': sql,
        'syntax_valid': False,
        'has_result': False,
        'num_rows': 0,
        'result_hash': None,
        'result_hash_ordered': None,
        'result_hash_basis': None,
        'result': None,
        'error_msg': None,
        'timeout': False,
    }

    if not sql or not sql.strip():
        result['error_msg'] = 'Empty SQL'
        _log_execution(problem_idx, sql, result, db_path, db_id, iteration, source, time.time() - start_time)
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
        # Store result as list (JSON serializable), preserving original ORDER BY
        original_rows = [list(row) for row in rows] if rows else []
        result['result'] = original_rows
        # Hash the full result, not the prompt preview. result_hash mirrors the
        # final strict eval equivalence (row-order insensitive, duplicate rows
        # collapsed); result_hash_ordered is kept for ORDER BY diagnostics.
        if rows:
            result['result_hash'] = stable_result_hash(original_rows, order_matters=False)
            result['result_hash_ordered'] = stable_result_hash(original_rows, order_matters=True)
            result['result_hash_basis'] = 'full_result_multiset'
        else:
            result['result_hash'] = 0
            result['result_hash_ordered'] = 0
            result['result_hash_basis'] = 'empty_result'
    except FunctionTimedOut:
        result['timeout'] = True
        result['error_msg'] = 'Execution timeout'
    except Exception as e:
        result['error_msg'] = str(e)

    # Log execution if logger is set
    _log_execution(problem_idx, sql, result, db_path, db_id, iteration, source, time.time() - start_time)

    return result


def _execute_single_for_pebble(db_path: str, candidate: str, timeout: float = 30) -> Dict[str, Any]:
    """
    Worker function for pebble ProcessPool.

    Note: Hard timeout is handled by pebble externally (kills process).
    Internal timeout via func_timeout may not work in child process (signal issues),
    but serves as soft backup for normal execution.
    """
    sql = extract_sql_from_response(candidate)
    return execute_sql_check(db_path, sql, timeout=timeout)


def _make_timeout_result(sql: str = '') -> Dict[str, Any]:
    """Create a timeout result dict."""
    return {
        'sql': sql,
        'syntax_valid': False,
        'has_result': False,
        'num_rows': 0,
        'result_hash': None,
        'result_hash_ordered': None,
        'result_hash_basis': None,
        'result': None,
        'error_msg': 'Process timeout (hard limit)',
        'timeout': True,
    }


def execute_candidates_parallel(
    candidates: List[str],
    db_path: str,
    timeout: float = DEFAULT_TIMEOUT,
    num_workers: int = DEFAULT_NUM_WORKERS
) -> List[Dict[str, Any]]:
    """
    Execute multiple SQL candidates in parallel with HARD timeout per task.

    Uses pebble ProcessPool for work-queue based execution:
    - Maintains constant load (new task starts as soon as one finishes)
    - Per-task hard timeout with automatic process kill
    - No batch waiting - maximum throughput

    Args:
        candidates: List of SQL candidate strings (raw responses)
        db_path: Path to SQLite database
        timeout: Per-query timeout in seconds (hard limit, enforced via process kill)
        num_workers: Number of parallel workers (default 32)

    Returns:
        List of execution result dicts (same order as input)
    """
    if not candidates:
        return []

    from pebble import ProcessPool
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    n = len(candidates)
    results = [None] * n

    with ProcessPool(max_workers=num_workers) as pool:
        # Schedule all tasks - pebble maintains work queue internally
        futures = {}
        for idx, candidate in enumerate(candidates):
            future = pool.schedule(
                _execute_single_for_pebble,
                args=(db_path, candidate, timeout),  # Pass timeout to worker
                timeout=timeout  # Pebble's hard timeout (kills process)
            )
            futures[future] = idx

        # Collect results as they complete
        for future in futures:
            idx = futures[future]
            try:
                results[idx] = future.result()
            except FuturesTimeoutError:
                # Task timed out - pebble already killed the process
                sql = extract_sql_from_response(candidates[idx])
                results[idx] = _make_timeout_result(sql)
            except Exception as e:
                # Other error
                sql = extract_sql_from_response(candidates[idx])
                results[idx] = {
                    'sql': sql,
                    'syntax_valid': False,
                    'has_result': False,
                    'num_rows': 0,
                    'result_hash': None,
                    'result_hash_ordered': None,
                    'result_hash_basis': None,
                    'result': None,
                    'error_msg': f'Worker error: {str(e)}',
                    'timeout': False,
                }

    return results


def execute_candidates_batch(
    problems_candidates: List[Tuple[str, List[str]]],
    timeout: float = DEFAULT_TIMEOUT,
    num_workers: int = DEFAULT_NUM_WORKERS
) -> List[List[Dict[str, Any]]]:
    """
    Execute candidates for multiple problems in a single batch.

    Uses pebble ProcessPool for work-queue based execution:
    - Maintains constant load (new task starts as soon as one finishes)
    - Per-task hard timeout with automatic process kill
    - No batch waiting - maximum throughput

    Args:
        problems_candidates: List of (db_path, candidates_list) tuples
        timeout: Per-query timeout in seconds (hard limit)
        num_workers: Number of parallel workers (default 32)

    Returns:
        List of result lists, one per problem (same order as input)
    """
    if not problems_candidates:
        return []

    from pebble import ProcessPool
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    # Flatten all candidates with their db_path
    flat_tasks = []  # (db_path, candidate)
    flat_candidates = []
    problem_sizes = []
    for db_path, candidates in problems_candidates:
        problem_sizes.append(len(candidates))
        for cand in candidates:
            flat_tasks.append((db_path, cand))
            flat_candidates.append(cand)

    if not flat_tasks:
        return [[] for _ in problems_candidates]

    n = len(flat_tasks)
    flat_results = [None] * n

    with ProcessPool(max_workers=num_workers) as pool:
        # Schedule all tasks - pebble maintains work queue internally
        futures = {}
        for idx, (db_path, candidate) in enumerate(flat_tasks):
            future = pool.schedule(
                _execute_single_for_pebble,
                args=(db_path, candidate, timeout),  # Pass timeout to worker
                timeout=timeout  # Pebble's hard timeout (kills process)
            )
            futures[future] = idx

        # Collect results as they complete
        for future in futures:
            idx = futures[future]
            try:
                flat_results[idx] = future.result()
            except FuturesTimeoutError:
                sql = extract_sql_from_response(flat_candidates[idx])
                flat_results[idx] = _make_timeout_result(sql)
            except Exception as e:
                sql = extract_sql_from_response(flat_candidates[idx])
                flat_results[idx] = {
                    'sql': sql,
                    'syntax_valid': False,
                    'has_result': False,
                    'num_rows': 0,
                    'result_hash': None,
                    'result_hash_ordered': None,
                    'result_hash_basis': None,
                    'result': None,
                    'error_msg': f'Worker error: {str(e)}',
                    'timeout': False,
                }

    # Unflatten results by problem
    results = []
    idx = 0
    for size in problem_sizes:
        results.append(flat_results[idx:idx + size])
        idx += size

    return results


# ==============================================================================
# Unified All-Metrics Evaluation (for both BIRD and Spider)
# ==============================================================================

def run_all_metrics(
    db_files: List[str],
    pred_sqls_list: List[List[str]],
    gold_sqls: List[str],
    sampling_num: int = None,
    num_cpus: int = DEFAULT_NUM_WORKERS,
    timeout: int = DEFAULT_TIMEOUT,
    permute_columns: bool = False,
    cached_exec_results: List[List[Dict]] = None,
    cached_gold_results: List[Dict] = None,
) -> Dict[str, Any]:
    """
    Unified all-metrics evaluation for Text2SQL.

    This is the SINGLE source of truth for all evaluation metrics:
    - greedy (first candidate)
    - avg@k for k in [4, 8, 16] or halving steps from sampling_num
    - all@k for k in [4, 8, 16]
    - major_voting@k for k in [4, 8, 16]
    - pass@k for k in [1, 4, 8, 16]

    Args:
        db_files: List of database file paths (one per question)
        pred_sqls_list: List of lists, each containing candidate SQLs per question
        gold_sqls: List of gold SQL queries
        sampling_num: Max candidates to consider per question (None = use all)
        num_cpus: Number of parallel workers
        timeout: Execution timeout per SQL
        permute_columns: If True, use precise column permutation comparison
        cached_exec_results: Optional pre-computed execution results from checkpoints.
            If provided, skip SQL re-execution for predictions (saves significant time).
            Format: List[List[Dict]] where each inner list has exec_info dicts with
            'result', 'has_result', 'syntax_valid' keys.
        cached_gold_results: Optional pre-computed gold SQL execution results.
            If provided, skip gold SQL re-execution (useful for grid search where
            the same gold SQLs are evaluated multiple times).
            Format: List[Dict] from execute_sqls_parallel.

    Returns:
        Dict with:
            - 'greedy': float accuracy
            - 'avg_at_<k>': mean candidate accuracy for each eval K
            - 'all_at_<k>': all candidates correct accuracy for each eval K
            - 'major_voting_<k>': float accuracy for each eval K
            - 'pass_at_<k>': float accuracy for each eval K
            - 'per_question_exec_results': List of per-question execution results
            - 'gold_exec_results': Gold SQL execution results
            - 'per_question_correctness': List of per-question correctness lists
    """
    num_questions = len(db_files)

    # Cap candidates per question
    per_question_pred_sqls = []
    per_question_counts = []
    for sqls in pred_sqls_list:
        if sampling_num is not None:
            sqls = sqls[:sampling_num]
        per_question_pred_sqls.append(sqls)
        per_question_counts.append(len(sqls))

    min_count = min(per_question_counts) if per_question_counts else 0
    max_count = max(per_question_counts) if per_question_counts else 0

    # Check if we can use cached execution results
    use_cache = False
    if cached_exec_results is not None and len(cached_exec_results) == num_questions:
        use_cache = all(
            len(cached_exec_results[q_idx] or []) >= per_question_counts[q_idx]
            for q_idx in range(num_questions)
        )

    if use_cache:
        print(f"[Eval] Using cached execution results (skipping {sum(per_question_counts)} SQL re-executions)")
        # Convert cached results to the format expected by the rest of the function
        per_question_exec_results = []
        for q_idx in range(num_questions):
            n = per_question_counts[q_idx]
            exec_infos = cached_exec_results[q_idx][:n]
            q_results = []
            for info in exec_infos:
                # Convert from checkpoint format to execute_sqls_parallel format
                result = info.get('result')
                # Convert list result to frozenset for comparison (if it's a list of lists)
                if result is not None and isinstance(result, list):
                    try:
                        result = frozenset(tuple(row) if isinstance(row, list) else row for row in result)
                    except (TypeError, ValueError):
                        # Some results may not be hashable, keep as-is
                        pass
                q_results.append({
                    'query_result': result,
                    'valid': 1 if info.get('has_result', False) or result is not None else 0,
                })
            per_question_exec_results.append(q_results)
    else:
        # No cache or invalid cache - execute all pred SQLs
        if cached_exec_results is not None:
            print(f"[Eval] Cached results invalid or incomplete, re-executing SQLs...")

        # Flatten all predictions with variable lengths
        flat_db_files = []
        flat_sqls = []
        question_boundaries = [0]
        for q_idx, (db_file, sqls) in enumerate(zip(db_files, per_question_pred_sqls)):
            flat_db_files.extend([db_file] * len(sqls))
            flat_sqls.extend(sqls)
            question_boundaries.append(question_boundaries[-1] + len(sqls))

        # Execute all pred SQLs in parallel
        pred_exec_results = execute_sqls_parallel(flat_db_files, flat_sqls, num_cpus, timeout)

        # Organize by question
        per_question_exec_results = []
        for q_idx in range(num_questions):
            start = question_boundaries[q_idx]
            end = question_boundaries[q_idx + 1]
            per_question_exec_results.append(pred_exec_results[start:end])

    # Execute gold SQLs (or use cache)
    if cached_gold_results is not None and len(cached_gold_results) == num_questions:
        print(f"[Eval] Using cached gold SQL results (skipping {num_questions} gold SQL executions)")
        gold_exec_results = cached_gold_results
    else:
        if cached_gold_results is not None:
            print(f"[Eval] Gold cache size mismatch, re-executing gold SQLs...")
        gold_exec_results = execute_sqls_parallel(db_files, gold_sqls, num_cpus, timeout)

    results = {
        'num_questions': num_questions,
        'min_candidates': min_count,
        'max_candidates': max_count,
        'per_question_exec_results': per_question_exec_results,
        'gold_exec_results': gold_exec_results,
        'per_question_pred_sqls': per_question_pred_sqls,
        'per_question_counts': per_question_counts,
    }

    metrics_by_mode = {
        "strict": _compute_all_metrics_variant(
            per_question_exec_results=per_question_exec_results,
            gold_exec_results=gold_exec_results,
            per_question_counts=per_question_counts,
            num_questions=num_questions,
            sampling_num=sampling_num,
            permute_columns=False,
        ),
        "permute": _compute_all_metrics_variant(
            per_question_exec_results=per_question_exec_results,
            gold_exec_results=gold_exec_results,
            per_question_counts=per_question_counts,
            num_questions=num_questions,
            sampling_num=sampling_num,
            permute_columns=True,
        ),
    }
    results["metrics_by_mode"] = metrics_by_mode
    results["per_question_correctness_by_mode"] = {
        mode: metrics["per_question_correctness"]
        for mode, metrics in metrics_by_mode.items()
    }

    # Keep strict mode at top level for backward compatibility.
    strict_metrics = metrics_by_mode["strict"]
    results["per_question_correctness"] = strict_metrics["per_question_correctness"]
    for key, value in strict_metrics.items():
        if key != "per_question_correctness":
            results[key] = value

    return results


def _json_safe(value: Any) -> Any:
    """Convert execution payloads such as frozensets/tuples into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [_json_safe(v) for v in sorted(value, key=repr)]
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        return str(value)


def _compact_eval_exec_result(info: Dict[str, Any]) -> Dict[str, Any]:
    if not info:
        return {}
    return {
        "valid": bool(info.get("valid", False)),
        "syntax_valid": info.get("syntax_valid"),
        "has_result": info.get("has_result"),
        "num_rows": info.get("num_rows", info.get("row_count")),
        "result_hash": _json_safe(info.get("result_hash")),
        "result_hash_ordered": _json_safe(info.get("result_hash_ordered")),
        "result_hash_basis": info.get("result_hash_basis"),
        "query_result": _json_safe(info.get("query_result", info.get("result"))),
        "error_msg": info.get("error_msg") or info.get("error_message"),
        "timeout": info.get("timeout"),
    }


def save_partial_pass_details(
    results: Dict[str, Any],
    pred_file: str,
    questions: Optional[List[str]] = None,
    db_ids: Optional[List[str]] = None,
    gold_sqls: Optional[List[str]] = None,
    k: int = 16,
    mode: str = "strict",
    output_path: Optional[str] = None,
) -> Optional[str]:
    """Save cases where pass@K succeeds but not all top-K candidates are correct."""
    metrics = get_metrics_for_mode(results, mode)
    correctness_by_mode = results.get("per_question_correctness_by_mode", {})
    mode_correctness = correctness_by_mode.get(mode) or metrics.get("per_question_correctness", [])
    if not mode_correctness:
        return None

    strict_correctness = correctness_by_mode.get("strict", [])
    permute_correctness = correctness_by_mode.get("permute", [])
    pred_sqls = results.get("per_question_pred_sqls", [])
    exec_results = results.get("per_question_exec_results", [])
    gold_results = results.get("gold_exec_results", [])
    counts = results.get("per_question_counts", [])
    num_questions = results.get("num_questions", len(mode_correctness))

    cases = []
    pass_count = 0
    all_count = 0
    for q_idx in range(num_questions):
        actual_k = min(k, counts[q_idx] if q_idx < len(counts) else 0)
        if actual_k <= 0 or q_idx >= len(mode_correctness):
            continue

        correctness = mode_correctness[q_idx][:actual_k]
        pass_ok = any(correctness)
        all_ok = len(correctness) == actual_k and all(correctness)
        pass_count += int(pass_ok)
        all_count += int(all_ok)
        if not pass_ok or all_ok:
            continue

        candidate_records = []
        sqls_q = pred_sqls[q_idx] if q_idx < len(pred_sqls) else []
        exec_q = exec_results[q_idx] if q_idx < len(exec_results) else []
        strict_q = strict_correctness[q_idx] if q_idx < len(strict_correctness) else []
        permute_q = permute_correctness[q_idx] if q_idx < len(permute_correctness) else []
        for cand_idx in range(actual_k):
            candidate_records.append({
                "cand_idx": cand_idx,
                "rank_1based": cand_idx + 1,
                "correct": bool(correctness[cand_idx]) if cand_idx < len(correctness) else False,
                "strict_correct": bool(strict_q[cand_idx]) if cand_idx < len(strict_q) else None,
                "permute_correct": bool(permute_q[cand_idx]) if cand_idx < len(permute_q) else None,
                "sql": sqls_q[cand_idx] if cand_idx < len(sqls_q) else "",
                "exec_info": _compact_eval_exec_result(exec_q[cand_idx] if cand_idx < len(exec_q) else {}),
            })

        case = {
            "problem_idx": q_idx,
            "db_id": db_ids[q_idx] if db_ids and q_idx < len(db_ids) else "",
            "question": questions[q_idx] if questions and q_idx < len(questions) else "",
            "gold_sql": gold_sqls[q_idx] if gold_sqls and q_idx < len(gold_sqls) else "",
            "gold_exec_info": _compact_eval_exec_result(gold_results[q_idx] if q_idx < len(gold_results) else {}),
            "k": k,
            "actual_k": actual_k,
            "mode": mode,
            "num_correct": sum(1 for ok in correctness if ok),
            "num_incorrect": actual_k - sum(1 for ok in correctness if ok),
            "pass_at_k": True,
            "all_at_k": False,
            "correctness": [bool(ok) for ok in correctness],
            "candidates": candidate_records,
        }
        cases.append(case)

    if output_path is None:
        output_path = pred_file.rsplit(".", 1)[0] + f"_pass@{k}_not_all_correct.json"

    payload = {
        "summary": {
            "pred_file": pred_file,
            "mode": mode,
            "k": k,
            "num_questions": num_questions,
            "pass_correct": pass_count,
            "all_correct": all_count,
            "partial_pass_count": len(cases),
            "pass_accuracy": pass_count / num_questions if num_questions else 0.0,
            "all_accuracy": all_count / num_questions if num_questions else 0.0,
            "partial_pass_rate": len(cases) / num_questions if num_questions else 0.0,
        },
        "cases": cases,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Partial pass@{k} details saved to: {output_path}")
    return output_path


def print_all_metrics(results: Dict[str, Any], dataset_name: str = "", report_style: str = "all"):
    """Print all metrics in a formatted table."""
    print(f"\n{'='*80}")
    print(f"ALL METRICS EVALUATION RESULTS {f'({dataset_name})' if dataset_name else ''}")
    print(f"{'='*80}")
    print(f"Total questions: {results['num_questions']}")
    print(f"Candidates per question: min={results['min_candidates']}, max={results['max_candidates']}")
    print(f"{'='*80}")

    def _print_mode_table(mode_name: str, title: str):
        metrics = get_metrics_for_mode(results, mode_name)
        if not metrics:
            return

        metric_ks = sorted(
            [int(key.split('_')[-1]) for key in metrics if key.startswith('major_voting_')],
            reverse=True,
        )
        avg_ks = sorted(
            [int(key.split('_')[-1]) for key in metrics if key.startswith('avg_at_')],
            reverse=True,
        )
        all_ks = sorted(
            [int(key.split('_')[-1]) for key in metrics if key.startswith('all_at_')],
            reverse=True,
        )
        pass_ks = sorted(
            [int(key.split('_')[-1]) for key in metrics if key.startswith('pass_at_')],
            reverse=True,
        )
        single_turn_ks = sorted(k for k in metric_ks if k in avg_ks and k in all_ks and k in pass_ks)

        print(f"\n{title}")
        print(f"{'─'*80}")
        if report_style == "single_turn":
            for k in single_turn_ks:
                avg_key = f'avg_at_{k}'
                all_key = f'all_at_{k}'
                maj_key = f'major_voting_{k}'
                pass_key = f'pass_at_{k}'
                print(
                    f"K={k:<2d}: Avg@{k}={metrics[avg_key]:.4f} ({metrics[avg_key]*100:.2f}%)  "
                    f"All@{k}={metrics[all_key]:.4f} ({metrics[all_key]*100:.2f}%)  "
                    f"Maj@{k}={metrics[maj_key]:.4f} ({metrics[maj_key]*100:.2f}%)  "
                    f"Pass@{k}={metrics[pass_key]:.4f} ({metrics[pass_key]*100:.2f}%)"
                )
        else:
            print(f"Greedy Search:        {metrics['greedy']:.4f} ({metrics['greedy']*100:.2f}%)")

        if report_style == "all":
            print(f"\nAvg@k:")
            for k in avg_ks:
                key = f'avg_at_{k}'
                print(f"  k={k:2d}:  {metrics[key]:.4f} ({metrics[key]*100:.2f}%)")

            print(f"\nAll@k:")
            for k in all_ks:
                key = f'all_at_{k}'
                print(f"  k={k:2d}:  {metrics[key]:.4f} ({metrics[key]*100:.2f}%)")

            print(f"\nMajor Voting:")
            for k in metric_ks:
                key = f'major_voting_{k}'
                if key in metrics:
                    print(f"  k={k:2d}:  {metrics[key]:.4f} ({metrics[key]*100:.2f}%)")

        if report_style != "single_turn":
            print(f"\nPass@k:")
            for k in pass_ks:
                key = f'pass_at_{k}'
                if key in metrics:
                    print(f"  k={k:2d}:  {metrics[key]:.4f} ({metrics[key]*100:.2f}%)")

    if "metrics_by_mode" in results:
        _print_mode_table("strict", "Strict Metrics (Column Order Sensitive)")
        _print_mode_table("permute", "Permute Metrics (Column Permutation Allowed)")
    else:
        _print_mode_table("strict", "Metrics")

    print(f"{'='*80}\n")
