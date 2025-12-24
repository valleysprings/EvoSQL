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
"""

import os
import re
import sqlite3
import sys
import random
import asyncio
import multiprocessing as mp
from typing import Tuple, Any, List, Set, Optional, Dict
from itertools import product
from collections import defaultdict
from func_timeout import func_timeout, FunctionTimedOut

# Import from centralized parsing module
from utils.parser.llm import extract_sql_from_response

random.seed(42)

# ==============================================================================
# Configuration Constants
# ==============================================================================
DEFAULT_NUM_WORKERS = 32      # Default parallel workers for SQL execution
DEFAULT_TIMEOUT = 30          # Default timeout per SQL query (seconds)

# Global for multiprocessing callback
_execution_results = None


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
        # Precise comparison: try column permutations
        return _result_eq_with_permutation(gold_list, pred_list, order_matters)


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

        # Count votes by result
        voting = {}
        for res in q_results:
            if res['valid'] == 0:
                continue
            result_key = str(res['query_result'])
            if result_key not in voting:
                voting[result_key] = {'votes': 0, 'sql': res['sql'], 'result': res['query_result']}
            voting[result_key]['votes'] += 1

        if voting:
            best = max(voting.values(), key=lambda x: x['votes'])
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

def execute_sql_check(db_path: str, sql: str, timeout: float = DEFAULT_TIMEOUT) -> Dict[str, Any]:
    """
    Execute SQL and check syntax + result (without comparing to gold).

    Used by self-evolve for intermediate iteration checks.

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
            - result: actual execution result
            - error_msg: str (if syntax error)
            - timeout: bool
    """
    result = {
        'sql': sql,
        'syntax_valid': False,
        'has_result': False,
        'num_rows': 0,
        'result_hash': None,
        'result': None,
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
        def sort_key(row):
            return tuple((0, v) if v is not None else (1, '') for v in row)
        sorted_rows = sorted([list(row) for row in rows], key=sort_key) if rows else []
        result['result'] = sorted_rows
        result['result_hash'] = hash(str(sorted_rows)) if rows else 0
    except FunctionTimedOut:
        result['timeout'] = True
        result['error_msg'] = 'Execution timeout'
    except Exception as e:
        result['error_msg'] = str(e)

    return result


def _execute_single_candidate(args):
    """Worker function for parallel execution (must be top-level for pickle)."""
    db_path, candidate, timeout = args
    sql = extract_sql_from_response(candidate)
    return execute_sql_check(db_path, sql, timeout)


# Global pool for reuse (avoid repeated creation/destruction)
_global_pool = None
_global_pool_size = None


def _get_pool(num_workers: int):
    """Get or create a global pool for reuse."""
    global _global_pool, _global_pool_size
    if _global_pool is None or _global_pool_size != num_workers:
        if _global_pool is not None:
            _global_pool.close()
            _global_pool.join()
        _global_pool = mp.Pool(processes=num_workers)
        _global_pool_size = num_workers
    return _global_pool


def execute_candidates_parallel(
    candidates: List[str],
    db_path: str,
    timeout: float = DEFAULT_TIMEOUT,
    num_workers: int = DEFAULT_NUM_WORKERS
) -> List[Dict[str, Any]]:
    """
    Execute multiple SQL candidates in parallel using multiprocessing.Pool.

    Used by self-evolve for batch execution during iterations.

    Args:
        candidates: List of SQL candidate strings (raw responses)
        db_path: Path to SQLite database
        timeout: Per-query timeout in seconds
        num_workers: Number of parallel workers (default 32)

    Returns:
        List of execution result dicts
    """
    if not candidates:
        return []

    # Prepare args for worker function
    args_list = [(db_path, cand, timeout) for cand in candidates]

    # Use global pool to avoid repeated creation/destruction
    pool = _get_pool(num_workers)
    results = pool.map(_execute_single_candidate, args_list)

    return results


def execute_candidates_batch(
    problems_candidates: List[Tuple[str, List[str]]],
    timeout: float = DEFAULT_TIMEOUT,
    num_workers: int = DEFAULT_NUM_WORKERS
) -> List[List[Dict[str, Any]]]:
    """
    Execute candidates for multiple problems in a single batch.

    This is much faster than calling execute_candidates_parallel for each problem
    because it only creates the Pool once.

    Args:
        problems_candidates: List of (db_path, candidates_list) tuples
        timeout: Per-query timeout in seconds
        num_workers: Number of parallel workers (default 32)

    Returns:
        List of result lists, one per problem (same order as input)
    """
    if not problems_candidates:
        return []

    # Flatten all candidates with their problem index
    flat_args = []
    problem_sizes = []
    for db_path, candidates in problems_candidates:
        problem_sizes.append(len(candidates))
        for cand in candidates:
            flat_args.append((db_path, cand, timeout))

    if not flat_args:
        return [[] for _ in problems_candidates]

    # Execute all at once
    pool = _get_pool(num_workers)
    flat_results = pool.map(_execute_single_candidate, flat_args)

    # Unflatten results by problem
    results = []
    idx = 0
    for size in problem_sizes:
        results.append(flat_results[idx:idx + size])
        idx += size

    return results
