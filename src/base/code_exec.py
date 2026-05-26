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
from utils.eval.sql_execution import execute_sql_check, execute_candidates_batch


def get_problem_log_idx(problem: Any, fallback_idx: int) -> int:
    """Return the stable dataset-level problem index for logs."""
    pool = getattr(problem, 'pool', None)
    meta = getattr(pool, 'problem_meta', {}) if pool is not None else {}
    value = meta.get('global_problem_idx', getattr(problem, 'global_problem_idx', fallback_idx))
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback_idx


def _merge_candidate_llm_metadata(
    request_output: Any,
    completion_output: Any,
    *,
    phase: str,
    iteration: int,
    prompt_idx: int,
    completion_idx: int,
    extra: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Build per-candidate LLM metadata from a request/completion pair."""
    prompt_token_ids = getattr(request_output, 'prompt_token_ids', None) if request_output is not None else None
    completion_token_ids = getattr(completion_output, 'token_ids', None) if completion_output is not None else None

    input_token_count = len(prompt_token_ids) if prompt_token_ids else None
    output_token_count = len(completion_token_ids) if completion_token_ids else None
    metadata = {
        'role': phase,
        'phase': phase,
        'iteration': iteration,
        'prompt_idx': prompt_idx,
        'completion_idx': completion_idx,
        'request_id': getattr(request_output, 'request_id', None) if request_output is not None else None,
        'infill_token_count': input_token_count,
        'prompt_token_count': input_token_count,
        'input_token_count': input_token_count,
        'completion_token_count': output_token_count,
        'output_token_count': output_token_count,
        'total_token_count': (
            (input_token_count or 0) + (output_token_count or 0)
            if input_token_count is not None or output_token_count is not None
            else None
        ),
        'finish_reason': getattr(completion_output, 'finish_reason', None) if completion_output is not None else None,
    }

    if extra:
        metadata.update({k: v for k, v in extra.items() if k != 'base_cands'})

    return metadata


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
    # Normalize input to grouped format: prob_idx -> [(raw_text, target, llm_metadata), ...]
    grouped = defaultdict(list)

    if metadata is not None:
        if len(responses_or_outputs) != len(metadata):
            raise ValueError(
                "execute_to_pool metadata/output length mismatch: "
                f"{len(metadata)} metadata entries for {len(responses_or_outputs)} outputs"
            )
        # Prompt-indexed outputs with per-prompt metadata
        for prompt_idx, (output, meta) in enumerate(zip(responses_or_outputs, metadata)):
            prob_idx = meta['prob_idx']
            target = meta.get('target', 'GENERAL')
            if hasattr(output, 'outputs'):
                for completion_idx, out in enumerate(output.outputs):
                    llm_metadata = _merge_candidate_llm_metadata(
                        output,
                        out,
                        phase=source,
                        iteration=iteration,
                        prompt_idx=prompt_idx,
                        completion_idx=completion_idx,
                        extra=meta,
                    )
                    grouped[prob_idx].append((out.text, target, llm_metadata))
            else:
                if isinstance(output, list):
                    iterable = enumerate(output)
                else:
                    iterable = [(0, output)]
                for completion_idx, raw_text in iterable:
                    llm_metadata = {
                        'role': source,
                        'phase': source,
                        'iteration': iteration,
                        'prompt_idx': prompt_idx,
                        'completion_idx': completion_idx,
                        'infill_token_count': None,
                        'prompt_token_count': None,
                        'input_token_count': None,
                        'completion_token_count': None,
                        'output_token_count': None,
                        'total_token_count': None,
                    }
                    llm_metadata.update({k: v for k, v in meta.items() if k != 'base_cands'})
                    grouped[prob_idx].append((raw_text, target, llm_metadata))
    else:
        for prob_idx, item in enumerate(responses_or_outputs):
            if hasattr(item, 'outputs'):
                for completion_idx, out in enumerate(item.outputs):
                    llm_metadata = _merge_candidate_llm_metadata(
                        item,
                        out,
                        phase=source,
                        iteration=iteration,
                        prompt_idx=prob_idx,
                        completion_idx=completion_idx,
                    )
                    grouped[prob_idx].append((out.text, "ELICIT", llm_metadata))
            else:
                for completion_idx, resp in enumerate(item):
                    grouped[prob_idx].append((
                        resp,
                        "ELICIT",
                        {
                            'role': source,
                            'phase': source,
                            'iteration': iteration,
                            'prompt_idx': prob_idx,
                            'completion_idx': completion_idx,
                            'infill_token_count': None,
                            'prompt_token_count': None,
                            'input_token_count': None,
                            'completion_token_count': None,
                            'output_token_count': None,
                            'total_token_count': None,
                        },
                    ))

    if not grouped:
        return 0

    # Batch SQL execution across all problems when db_path is available.
    # Keep a serial fallback for non-SQL tasks or environments where the
    # process pool backend is unavailable.
    problem_indices = sorted(grouped.keys())
    batched_problem_indices = []
    batched_inputs = []
    exec_results_by_problem = {}

    for prob_idx in problem_indices:
        items = grouped[prob_idx]
        problem = problems[prob_idx]
        if problem.db_path:
            batched_problem_indices.append(prob_idx)
            batched_inputs.append((problem.db_path, [raw_text for raw_text, _, _ in items]))

    if batched_inputs:
        try:
            batched_results = execute_candidates_batch(
                batched_inputs,
                timeout=sql_timeout,
                num_workers=max(1, num_workers),
            )
            for prob_idx, result_list in zip(batched_problem_indices, batched_results):
                exec_results_by_problem[prob_idx] = result_list
        except Exception:
            exec_results_by_problem = {}

    # Process each problem: attach execution results and add to pool.
    total_added = 0
    for prob_idx in problem_indices:
        items = grouped[prob_idx]
        problem = problems[prob_idx]
        log_problem_idx = get_problem_log_idx(problem, prob_idx)
        db_path = problem.db_path
        pool = problem.pool
        batch_results = exec_results_by_problem.get(prob_idx)

        round_candidates = []
        for item_idx, (raw_text, target, llm_metadata) in enumerate(items):
            llm_metadata = dict(llm_metadata or {})
            llm_metadata.setdefault('local_problem_idx', prob_idx)
            llm_metadata['problem_idx'] = log_problem_idx
            llm_metadata['global_problem_idx'] = log_problem_idx

            if batch_results is not None:
                exec_info = batch_results[item_idx]
                sql = exec_info.get('sql') or extract_sql_from_response(raw_text)
            else:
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
                llm_metadata=llm_metadata,
            )
            round_candidates.append(cand)

            if exec_logger:
                exec_logger.log_execution(
                    problem_idx=log_problem_idx,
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
        problem.candidates = round_candidates
        if hasattr(problem, 'candidate_history'):
            problem.candidate_history.append(round_candidates)
        total_added += sum(1 for c in round_candidates if c.valid)

    return total_added
