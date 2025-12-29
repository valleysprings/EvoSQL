"""
Execute Operator - SQL execution and pool management.

Handles:
- SQL extraction from LLM responses
- Batch SQL execution against database
- Adding candidates to problem pools
"""

from collections import defaultdict
from typing import List, Dict, Any, Optional, Callable
import threading


def execute_to_pool(
    problems: List[Dict],
    responses_or_outputs,
    metadata: List[Dict] = None,
    source: str = "elicit",
    iteration: int = 0,
    # Dependencies (passed from caller)
    extract_sql_fn: Callable = None,
    execute_batch_fn: Callable = None,
    sql_timeout: float = 30.0,
    num_workers: int = 4,
    exec_logger = None,
    thread_lock: threading.Lock = None,
) -> int:
    """
    Execute SQL and add to pool.

    Handles both:
    - Round 0 elicit responses: List[List[str]] (responses per problem)
    - Round 1+ mutation outputs: vLLM outputs with metadata

    Args:
        problems: List of problem dicts
        responses_or_outputs: Either List[List[str]] or vLLM outputs
        metadata: Metadata list for mutation outputs (prob_idx, target)
        source: Source label ("elicit", "mutation", "overgen")
        iteration: Current iteration number
        extract_sql_fn: Function to extract SQL from raw response
        execute_batch_fn: Function to batch execute SQL
        sql_timeout: Timeout for SQL execution
        num_workers: Number of parallel workers
        exec_logger: Logger for execution results
        thread_lock: Optional lock for thread-safe pool updates

    Returns:
        Total number of candidates added
    """
    # Normalize input to grouped format: prob_idx -> [(raw_text, target), ...]
    grouped = defaultdict(list)

    if metadata is not None:
        # Mutation outputs with metadata
        for output, meta in zip(responses_or_outputs, metadata):
            prob_idx = meta['prob_idx']
            target = meta.get('target', 'GENERAL')
            for out in output.outputs:
                grouped[prob_idx].append((out.text, target))
    else:
        # Elicit responses: List[List[str]]
        for prob_idx, resps in enumerate(responses_or_outputs):
            for resp in resps:
                grouped[prob_idx].append((resp, "ELICIT"))

    if not grouped:
        return 0

    # Collect (db_path, candidates) pairs, sorted by prob_idx
    sorted_prob_idxs = sorted(grouped.keys())
    batch_inputs = []  # [(db_path, [raw_texts]), ...]
    items_per_problem = []  # [(prob_idx, items), ...]

    for prob_idx in sorted_prob_idxs:
        items = grouped[prob_idx]
        problem = problems[prob_idx]
        db_path = problem.get('db_path')
        raw_texts = [item[0] for item in items]

        if db_path:
            batch_inputs.append((db_path, raw_texts))
            items_per_problem.append((prob_idx, items))
        else:
            # No db_path, just extract SQL without execution
            pool = problem['pool']
            for raw_text, target in items:
                sql = extract_sql_fn(raw_text) if extract_sql_fn else raw_text
                cand = {
                    'sql': sql,
                    'raw_response': raw_text,
                    'exec_info': {'sql': sql},
                    'mutation_target': target,
                    'source': source,
                    'created_iter': iteration,
                }
                pool.add(cand)
                problem.setdefault('all_candidates', []).append(cand)

    if not batch_inputs:
        return 0

    # Batch execute
    batch_results = execute_batch_fn(
        batch_inputs,
        timeout=sql_timeout,
        num_workers=num_workers
    )

    # Distribute results back to pools
    total_added = 0
    for (prob_idx, items), exec_infos in zip(items_per_problem, batch_results):
        problem = problems[prob_idx]
        pool = problem['pool']

        for (raw_text, target), exec_info in zip(items, exec_infos):
            sql = exec_info.get('sql', '')
            cand = {
                'sql': sql,
                'raw_response': raw_text,
                'exec_info': exec_info,
                'mutation_target': target,
                'source': source,
                'created_iter': iteration,
            }

            # Thread-safe pool update
            if thread_lock:
                with thread_lock:
                    if pool.add(cand):
                        total_added += 1
                    problem.setdefault('all_candidates', []).append(cand)
            else:
                if pool.add(cand):
                    total_added += 1
                problem.setdefault('all_candidates', []).append(cand)

            # Log execution result
            if exec_logger:
                exec_logger.log_execution(
                    problem_idx=prob_idx,
                    sql=sql,
                    exec_info=exec_info,
                    db_id=problem.get('db_id', ''),
                    iteration=iteration,
                    source=source,
                )

    return total_added
