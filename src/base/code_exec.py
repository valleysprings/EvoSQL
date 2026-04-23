"""
Execute Operator - SQL execution and pool management.

Handles:
- SQL extraction from LLM responses
- Batch SQL execution against database
- Adding candidates to problem pools
"""

from collections import defaultdict
from datetime import datetime
from typing import List, Dict, Any, Callable

from base.structures import Candidate
from utils.parser.llm import extract_sql_from_response
from utils.eval.sql_execution import execute_sql_check


def execute_to_pool(
    problems,
    responses_or_outputs,
    metadata: List[Dict] = None,
    source: str = "elicit",
    iteration: int = 0,
    sql_timeout: float = 30.0,
    num_workers: int = 32,
    exec_logger=None,
) -> int:
    """
    Extract SQL, execute, and add candidates to pool.

    Uses pool.add_candidates() to ensure proper round tracking,
    current_iter update, and all_candidates bookkeeping.

    Args:
        problems: List of problem dicts
        responses_or_outputs: Either List[List[str]] or vLLM outputs
        metadata: Metadata list for mutation outputs (prob_idx, target)
        source: Source label ("elicit", "mutation")
        iteration: Current iteration number
        sql_timeout: Timeout for SQL execution
        num_workers: Number of parallel workers
        exec_logger: Logger for execution results

    Returns:
        Total number of valid candidates added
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

    # Process each problem: extract SQL, execute, add to pool via add_candidates
    total_added = 0
    for prob_idx in sorted(grouped.keys()):
        items = grouped[prob_idx]
        problem = problems[prob_idx]
        db_path = problem.db_path
        pool = problem.pool

        round_candidates = []
        for raw_text, target in items:
            sql = extract_sql_from_response(raw_text)

            if db_path:
                exec_info = execute_sql_check(db_path=db_path, sql=sql, timeout=sql_timeout)
            else:
                exec_info = {'sql': sql}

            cand = Candidate(
                sql=sql,
                raw_response=raw_text,
                exec_info=exec_info,
                source=source,
                created_iter=iteration,
                created_at=datetime.now().isoformat(),
            )
            round_candidates.append(cand)

            if exec_logger:
                exec_logger.log_execution(
                    problem_idx=prob_idx,
                    sql=sql,
                    exec_info=exec_info,
                    db_id=problem.db_id,
                    iteration=iteration,
                    source=source,
                )

        # add_candidates: appends to pool.candidates (via add()),
        # tracks in all_candidates + rounds, updates current_iter
        pool.add_candidates(
            iteration=iteration,
            candidates=round_candidates,
            source=source,
        )
        total_added += sum(1 for c in round_candidates if c.valid)

    return total_added
