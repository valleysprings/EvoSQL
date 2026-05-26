"""
Grid Search Evaluation for Test-Time Scaling.

Optimized evaluation pipeline:
- Phase 1: Load gold data and execute gold SQLs ONCE
- Phase 2: Extract T=1,2,3,4 from checkpoints (with cached exec_infos)
- Phase 3: Evaluate all (T, M, K) configurations using cached results

Key optimizations:
- Prediction SQLs: Use cached exec_infos from checkpoints (no re-execution)
- Gold SQLs: Execute once, reuse across all (T, M, K) configurations
"""
import os
import json
import csv
import pickle
import hashlib
import sys
from typing import List, Dict, Any, Optional

from utils.parser.llm import extract_sql_from_response
from utils.eval.sql_execution import (
    run_all_metrics,
    execute_sqls_parallel,
    print_all_metrics,
    get_metrics_for_mode,
    compare_results,
    DEFAULT_NUM_WORKERS,
    DEFAULT_TIMEOUT,
)
from memory.pool import Pool
from utils.parser.args import (
    load_yaml_config,
    require_config_float,
    require_config_int,
)

csv.field_size_limit(sys.maxsize)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def _get_gold_cache_root() -> str:
    return os.environ.get("TTS2_GT_EXEC_CACHE_DIR", os.path.join("eval_tmp", "gold_exec_cache"))


def _gold_cache_manifest(
    dataset: str,
    db_files: List[str],
    gold_sqls: List[str],
    timeout: int,
) -> Dict[str, Any]:
    items = []
    for db_file, sql in zip(db_files, gold_sqls):
        abs_db_file = os.path.abspath(db_file)
        try:
            stat = os.stat(abs_db_file)
            db_stat = {
                "mtime_ns": stat.st_mtime_ns,
                "size": stat.st_size,
            }
        except OSError:
            db_stat = {
                "mtime_ns": None,
                "size": None,
            }
        items.append({
            "db_file": abs_db_file,
            "sql": sql,
            **db_stat,
        })

    return {
        "version": 1,
        "dataset": dataset,
        "timeout": timeout,
        "items": items,
    }


def _gold_cache_paths(
    dataset: str,
    db_files: List[str],
    gold_sqls: List[str],
    timeout: int,
):
    manifest = _gold_cache_manifest(dataset, db_files, gold_sqls, timeout)
    manifest_blob = json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8")
    cache_key = hashlib.sha256(manifest_blob).hexdigest()
    cache_root = _get_gold_cache_root()
    safe_dataset = dataset.replace("/", "_")
    cache_file = os.path.join(cache_root, f"{safe_dataset}_{cache_key}.json")
    lock_file = os.path.join(cache_root, f"{safe_dataset}_{cache_key}.lock")
    return cache_file, lock_file, cache_key, manifest


def _json_safe_value(value: Any):
    if isinstance(value, bytes):
        return {"__bytes_hex__": value.hex()}
    if isinstance(value, tuple):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, list):
        return [_json_safe_value(item) for item in value]
    return value


def _restore_json_safe_value(value: Any):
    if isinstance(value, dict) and set(value.keys()) == {"__bytes_hex__"}:
        try:
            return bytes.fromhex(value["__bytes_hex__"])
        except ValueError:
            return value
    if isinstance(value, list):
        return [_restore_json_safe_value(item) for item in value]
    return value


def _serialize_query_result(query_result: Any):
    if isinstance(query_result, frozenset):
        return [
            _json_safe_value(list(row) if isinstance(row, tuple) else row)
            for row in sorted(query_result, key=repr)
        ]
    if isinstance(query_result, tuple):
        return _json_safe_value(list(query_result))
    if isinstance(query_result, list):
        return [
            _json_safe_value(list(row) if isinstance(row, tuple) else row)
            for row in query_result
        ]
    return _json_safe_value(query_result)


def _restore_query_result(query_result: Any):
    query_result = _restore_json_safe_value(query_result)
    if isinstance(query_result, list):
        try:
            return frozenset(
                tuple(row) if isinstance(row, list) else row
                for row in query_result
            )
        except (TypeError, ValueError):
            return query_result
    return query_result


def _serialize_gold_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    serialized = []
    for result in results:
        item = dict(result)
        item["query_result"] = _serialize_query_result(item.get("query_result"))
        serialized.append(item)
    return serialized


def _restore_gold_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    restored = []
    for result in results:
        item = dict(result)
        item["query_result"] = _restore_query_result(item.get("query_result"))
        restored.append(item)
    return restored


def _read_gold_exec_cache(cache_file: str, cache_key: str, expected_count: int):
    if not os.path.exists(cache_file):
        return None
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None

    if payload.get("cache_key") != cache_key:
        return None

    results = payload.get("results")
    if not isinstance(results, list) or len(results) != expected_count:
        return None

    return _restore_gold_results(results)


def _write_gold_exec_cache(
    cache_file: str,
    cache_key: str,
    manifest: Dict[str, Any],
    results: List[Dict[str, Any]],
):
    payload = {
        "cache_key": cache_key,
        "manifest": manifest,
        "results": _serialize_gold_results(results),
    }
    tmp_file = f"{cache_file}.tmp.{os.getpid()}"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp_file, cache_file)


def _acquire_cache_lock(lock_file: str):
    lock_fh = open(lock_file, "w")
    try:
        import fcntl
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
    except Exception:
        pass
    return lock_fh


def _release_cache_lock(lock_fh):
    try:
        import fcntl
        fcntl.flock(lock_fh, fcntl.LOCK_UN)
    except Exception:
        pass
    lock_fh.close()


def load_or_execute_gold_results(
    dataset: str,
    db_files: List[str],
    gold_sqls: List[str],
    num_workers: int = DEFAULT_NUM_WORKERS,
    timeout: int = DEFAULT_TIMEOUT,
    logger: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Load cached gold SQL execution results or execute and cache them once."""
    if _env_flag("TTS2_DISABLE_GT_EXEC_CACHE", default=False):
        if logger:
            logger.info("[GT Cache] Disabled; executing gold SQLs")
        return execute_sqls_parallel(db_files, gold_sqls, num_workers, timeout)

    cache_file, lock_file, cache_key, manifest = _gold_cache_paths(
        dataset=dataset,
        db_files=db_files,
        gold_sqls=gold_sqls,
        timeout=timeout,
    )
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)

    cached = _read_gold_exec_cache(cache_file, cache_key, len(gold_sqls))
    if cached is not None:
        if logger:
            logger.info(f"[GT Cache] Loaded cached gold SQL results: {cache_file}")
        return cached

    lock_fh = _acquire_cache_lock(lock_file)
    try:
        cached = _read_gold_exec_cache(cache_file, cache_key, len(gold_sqls))
        if cached is not None:
            if logger:
                logger.info(f"[GT Cache] Loaded cached gold SQL results after lock wait: {cache_file}")
            return cached

        if logger:
            logger.info(f"[GT Cache] Miss; executing {len(gold_sqls)} gold SQLs")
        results = execute_sqls_parallel(db_files, gold_sqls, num_workers, timeout)
        _write_gold_exec_cache(cache_file, cache_key, manifest, results)
        if logger:
            logger.info(f"[GT Cache] Saved gold SQL results: {cache_file}")
        return results
    finally:
        _release_cache_lock(lock_fh)


def build_eval_k_values(max_k: int) -> List[int]:
    """Build evaluation K values as descending halving steps down to 4."""
    if max_k <= 0:
        return []

    values = []
    current = max_k
    while current >= 4:
        values.append(current)
        if current == 4:
            break
        current //= 2

    if not values:
        values.append(max_k)

    deduped = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


def resolve_single_turn_pred_file(output_dir: str, dataset: str) -> str:
    """Resolve the single-turn prediction file, preferring the unified filename."""
    unified_file = os.path.join(output_dir, f'{dataset}_results.json')
    legacy_file = os.path.join(output_dir, f'{dataset}_self_evolve_results.json')
    return unified_file if os.path.exists(unified_file) or not os.path.exists(legacy_file) else legacy_file


def _run_evolve_on_data(
    args, evolve, data, M, output_dir, m_suffix,
    time_logger, logger, print_config=True,
    initial_problems=None, start_iter_override=None, candidate_file_suffix="",
):
    """Run evolution loop on a (possibly chunked) subset of data for a single M value."""
    evolve.m_suffix = m_suffix
    m_tag = _m_tag(M)
    _set_evolve_m_log_dir(evolve, m_tag)

    problems = initial_problems if initial_problems is not None else Pool.initialize_problems(data)
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_iter = 0 if start_iter_override is None else start_iter_override
    if getattr(args, 'resume_from_elicit', False) and start_iter_override is None and initial_problems is None:
        elicit_checkpoint = os.path.join(checkpoint_dir, 'problems_iter_0.pkl')
        if os.path.exists(elicit_checkpoint):
            with open(elicit_checkpoint, 'rb') as f:
                problems = pickle.load(f)
            start_iter = 1
            logger.info(
                f"Resume-from-elicit: loaded {elicit_checkpoint}; "
                "checking early stop before iteration 1"
            )
        else:
            logger.info(
                f"Resume-from-elicit: missing {elicit_checkpoint}; "
                "rerunning elicit from iteration 0"
            )

    if print_config:
        evolve.print_config(args.K, M, args.T, args.temperature, args.max_tokens)

    for iteration in range(start_iter, args.T):
        problems = evolve.run_iteration(
            problems=problems,
            K=args.K,
            M=M,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            iteration=iteration,
            T=args.T,
            seed=args.seed,
        )
        Pool.save_all(problems, checkpoint_dir, iteration)

        if problems and problems[0]._evolve_terminated:
            logger.info(f"Evolution terminated early at iteration {iteration}")
            break

    # Save pool candidates to JSONL if debug mode
    if args.debug:
        if evolve.method_tag == "single_turn":
            log_dir = os.path.join('logs', 'single_turn', evolve.limit_prefix, evolve.dataset, evolve.model_tag)
        else:
            log_dir = _log_dir_for_evolve(evolve, m_tag)

        candidate_dir = os.path.join(log_dir, 'candidate')
        jsonl_file = os.path.join(
            candidate_dir,
            f'{evolve.model_tag}{m_suffix}{candidate_file_suffix}_candidates.jsonl',
        )
        stats = Pool.save_all_to_jsonl(problems, jsonl_file)
        logger.info(
            f"Saved candidates to: {jsonl_file} "
            f"({stats['problems']} problems, {stats['candidates']} candidates)"
        )

    return output_dir


def _clone_problems(problems):
    """Deep-copy a problem list via pickle to isolate state across M runs."""
    return pickle.loads(pickle.dumps(problems))


def _with_global_problem_indices(dataset, start: int = 0):
    """Return shallow-copied records carrying their original dataset index."""
    indexed = []
    for offset, item in enumerate(dataset):
        record = dict(item)
        record.setdefault('global_problem_idx', start + offset)
        indexed.append(record)
    return indexed


def _chunk_checkpoint_for_iter(output_dir: str, chunk_idx: int, target_iter: int):
    """Return this chunk's checkpoint at target_iter, or latest <= target_iter."""
    checkpoint_dir = os.path.join(output_dir, f'chunk_{chunk_idx}', 'checkpoints')
    exact = os.path.join(checkpoint_dir, f'problems_iter_{target_iter}.pkl')
    if os.path.exists(exact):
        return exact, target_iter, False

    for fallback_iter in range(target_iter - 1, -1, -1):
        fallback = os.path.join(checkpoint_dir, f'problems_iter_{fallback_iter}.pkl')
        if os.path.exists(fallback):
            return fallback, fallback_iter, True

    return None, None, False


def _problem_global_idx(problem, fallback_idx: int):
    pool = getattr(problem, 'pool', None)
    meta = getattr(pool, 'problem_meta', {}) if pool is not None else {}
    value = meta.get('global_problem_idx', getattr(problem, 'global_problem_idx', None))
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback_idx


def _sort_and_check_merged_problems(merged_problems, logger=None):
    indexed = [
        (_problem_global_idx(problem, fallback_idx), fallback_idx, problem)
        for fallback_idx, problem in enumerate(merged_problems)
    ]
    indexed.sort(key=lambda item: (item[0], item[1]))

    sorted_problems = [problem for _global_idx, _fallback_idx, problem in indexed]
    global_indices = [global_idx for global_idx, _fallback_idx, _problem in indexed]
    if logger and global_indices:
        duplicates = len(global_indices) - len(set(global_indices))
        expected = list(range(min(global_indices), min(global_indices) + len(global_indices)))
        if duplicates or global_indices != expected:
            logger.warning(
                "Merged checkpoint problem indices are not contiguous: "
                f"n={len(global_indices)}, min={min(global_indices)}, max={max(global_indices)}, "
                f"duplicates={duplicates}"
            )

    return sorted_problems


def _merge_chunk_checkpoints(
    output_dir: str,
    total_iterations: int,
    logger=None,
) -> None:
    chunk_dirs = []
    if not os.path.isdir(output_dir):
        return
    for name in os.listdir(output_dir):
        if not name.startswith('chunk_'):
            continue
        try:
            chunk_idx = int(name.split('_', 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoint_dir = os.path.join(output_dir, name, 'checkpoints')
        if os.path.isdir(checkpoint_dir):
            chunk_dirs.append(chunk_idx)

    if not chunk_dirs:
        return

    chunk_dirs.sort()
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    for t in range(total_iterations):
        merged_problems = []
        missing_chunks = []
        fallback_chunks = []
        for ci in chunk_dirs:
            chunk_ckpt, used_iter, used_fallback = _chunk_checkpoint_for_iter(output_dir, ci, t)
            if chunk_ckpt is None:
                missing_chunks.append(ci)
                continue
            if used_fallback:
                fallback_chunks.append((ci, used_iter))
            with open(chunk_ckpt, 'rb') as fh:
                merged_problems.extend(pickle.load(fh))

        if missing_chunks:
            if logger:
                logger.warning(
                    f"  iter_{t}: missing checkpoints for chunks {missing_chunks}; "
                    "merged checkpoint skipped"
                )
            continue
        if not merged_problems:
            continue

        merged_problems = _sort_and_check_merged_problems(merged_problems, logger=logger)
        merged_ckpt = os.path.join(checkpoint_dir, f'problems_iter_{t}.pkl')
        with open(merged_ckpt, 'wb') as fh:
            pickle.dump(merged_problems, fh)
        if logger:
            logger.info(f"  Merged checkpoint iter_{t}: {len(merged_problems)} problems")
            if fallback_chunks:
                logger.info(f"    carried forward early-stopped chunks for iter_{t}: {fallback_chunks}")


def _save_merged_candidates_jsonl(
    checkpoint_dir: str,
    target_iter: int,
    log_dir: str,
    model_tag: str,
    m_suffix: str,
    logger=None,
) -> None:
    checkpoint_file = os.path.join(checkpoint_dir, f'problems_iter_{target_iter}.pkl')
    if not os.path.exists(checkpoint_file):
        if logger:
            logger.warning(
                f"  Skipped merged candidate export: missing {checkpoint_file}"
            )
        return

    with open(checkpoint_file, 'rb') as fh:
        problems = pickle.load(fh)

    candidate_dir = os.path.join(log_dir, 'candidate')
    jsonl_file = os.path.join(candidate_dir, f'{model_tag}{m_suffix}_candidates.jsonl')
    stats = Pool.save_all_to_jsonl(problems, jsonl_file)
    if logger:
        logger.info(
            f"  Saved merged candidates to: {jsonl_file} "
            f"({stats['problems']} problems, {stats['candidates']} candidates)"
        )


def _m_tag(M: int) -> str:
    return f"M{M}"


def _output_dir_for_m(base_dir: str, M: int) -> str:
    return os.path.join(base_dir, _m_tag(M))


def _log_dir_for_evolve(evolve, m_tag: str) -> str:
    if evolve.method_tag == "single_turn":
        base_log_dir = os.path.join(
            'logs', 'single_turn', evolve.limit_prefix, evolve.dataset, evolve.model_tag
        )
    else:
        base_log_dir = os.path.join(
            'logs', 'multi_turn', evolve.limit_prefix, evolve.method_tag,
            m_tag, evolve.dataset, evolve.model_tag
        )

    log_suffix = getattr(evolve, 'log_suffix', '')
    if log_suffix:
        base_log_dir = os.path.join(base_log_dir, log_suffix)
    return base_log_dir


def _set_evolve_m_log_dir(evolve, m_tag: str) -> None:
    if evolve.method_tag == "single_turn":
        return

    base_log_dir = _log_dir_for_evolve(evolve, m_tag)
    for attr_name, subdir in (('llm_logger', 'llm'), ('critic_logger', 'execution')):
        logger_obj = getattr(evolve, attr_name, None)
        if logger_obj is not None:
            logger_obj.log_dir = os.path.join(base_log_dir, subdir)


def _exp_dir_for_m(base_dir: str, M_values: List[int], M: int) -> str:
    tagged_dir = _output_dir_for_m(base_dir, M)
    if os.path.exists(tagged_dir) or len(M_values) != 1:
        return tagged_dir

    # Backward-compatible eval-only fallback for older single-M runs.
    legacy_checkpoint_dir = os.path.join(base_dir, "checkpoints")
    if os.path.exists(legacy_checkpoint_dir):
        return base_dir
    return tagged_dir


def _prepare_shared_round0_state(
    args,
    evolve,
    data,
    shared_M,
    time_logger,
    logger,
):
    """
    Run iteration 0 once for a dataset slice and return the resulting problems.

    Round 0 in self/co-evolve depends on K but not on the M sweep value, so its
    generated candidates and execution results can be reused across multiple M
    runs that only diverge from iteration 1 onward.
    """
    _set_evolve_m_log_dir(evolve, _m_tag(shared_M))
    problems = Pool.initialize_problems(data)
    logger.info(f"[Shared Round 0] Preparing reusable initial state for {len(problems)} problems")
    problems = evolve.run_iteration(
        problems=problems,
        K=args.K,
        M=shared_M,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        iteration=0,
        T=args.T,
        seed=args.seed,
    )
    return problems


def run_grid_eval(
    args,
    evolve,
    dataset,
    M_values: list,
    time_logger,
    logger,
):
    """
    Run evolution experiments for multiple M values.
    Supports --chunk-size for memory-efficient processing (model loaded once).
    """
    dataset = _with_global_problem_indices(dataset, 0)
    chunk_size = getattr(args, 'chunk_size', None)
    share_round0 = (
        not args.eval_only
        and not getattr(args, 'resume_from_elicit', False)
        and len(M_values) > 1
        and args.T > 1
        and getattr(args, 'method', None) in {'self-evolve', 'co-evolve'}
    )
    shared_M = M_values[0] if M_values else 1

    if not args.eval_only:
        if share_round0:
            logger.info(
                f"[Shared Round 0] Reusing iteration 0 across M={M_values}; "
                f"round 0 runs once, per-M runs resume from iteration 1"
            )
        shared_round0_states = {}
        for M in M_values:
            m_tag = _m_tag(M)
            output_dir = _output_dir_for_m(args.output, M)
            m_suffix = f'_{m_tag}'

            if chunk_size and len(dataset) > chunk_size:
                num_chunks = (len(dataset) + chunk_size - 1) // chunk_size
                logger.subsection(f"M={M} Chunked ({num_chunks} chunks × {chunk_size})")
                logger.info(f"Output: {output_dir}")

                chunk_results = []
                for ci in range(num_chunks):
                    start = ci * chunk_size
                    end = min(start + chunk_size, len(dataset))
                    chunk = _with_global_problem_indices(dataset[start:end], start)
                    chunk_dir = os.path.join(output_dir, f'chunk_{ci}')

                    logger.info(f"── Chunk {ci+1}/{num_chunks}: problems [{start}, {end}) ({len(chunk)} items)")
                    if share_round0:
                        if ci not in shared_round0_states:
                            shared_round0_states[ci] = _prepare_shared_round0_state(
                                args=args,
                                evolve=evolve,
                                data=chunk,
                                shared_M=shared_M,
                                time_logger=time_logger,
                                logger=logger,
                            )
                        shared_initial = _clone_problems(shared_round0_states[ci])
                        Pool.save_all(shared_initial, os.path.join(chunk_dir, 'checkpoints'), 0)
                        result_file = _run_evolve_on_data(
                            args, evolve, chunk, M, chunk_dir, m_suffix,
                            time_logger, logger, print_config=(ci == 0),
                            initial_problems=shared_initial, start_iter_override=1,
                            candidate_file_suffix=f'_chunk{ci}',
                        )
                    else:
                        result_file = _run_evolve_on_data(
                            args, evolve, chunk, M, chunk_dir, m_suffix,
                            time_logger, logger, print_config=(ci == 0),
                            candidate_file_suffix=f'_chunk{ci}',
                        )
                    chunk_results.append(result_file)
                    logger.info(f"── Chunk {ci+1}/{num_chunks} done")

                # Merge checkpoints for all iterations.
                _merge_chunk_checkpoints(output_dir, args.T, logger=logger)
                checkpoint_dir = os.path.join(output_dir, 'checkpoints')
                for t in range(args.T):
                    merged_ckpt = os.path.join(checkpoint_dir, f'problems_iter_{t}.pkl')
                    if not os.path.exists(merged_ckpt):
                        continue
                    result_file = os.path.join(output_dir, f'{args.dataset}_T{t+1}_results.json')
                    extract_checkpoint(
                        merged_ckpt,
                        result_file,
                        max_candidates=args.K,
                        greedy_selection=(
                            "first_valid" if getattr(args, "method", "") == "self-evolve" else "first"
                        ),
                    )
                    logger.info(f"  Extracted T{t+1} results: {result_file}")
                if args.debug:
                    _save_merged_candidates_jsonl(
                        checkpoint_dir=checkpoint_dir,
                        target_iter=args.T - 1,
                        log_dir=_log_dir_for_evolve(evolve, m_tag),
                        model_tag=evolve.model_tag,
                        m_suffix=m_suffix,
                        logger=logger,
                    )
            else:
                logger.subsection(f"M={M} Experiment")
                logger.info(f"Output: {output_dir}")
                if share_round0:
                    if 'full' not in shared_round0_states:
                        shared_round0_states['full'] = _prepare_shared_round0_state(
                            args=args,
                            evolve=evolve,
                            data=dataset,
                            shared_M=shared_M,
                            time_logger=time_logger,
                            logger=logger,
                        )
                    shared_initial = _clone_problems(shared_round0_states['full'])
                    Pool.save_all(shared_initial, os.path.join(output_dir, 'checkpoints'), 0)
                    _run_evolve_on_data(
                        args, evolve, dataset, M, output_dir, m_suffix,
                        time_logger, logger,
                        initial_problems=shared_initial, start_iter_override=1,
                    )
                else:
                    _run_evolve_on_data(
                        args, evolve, dataset, M, output_dir, m_suffix,
                        time_logger, logger,
                    )
                logger.info(f"M={M} completed, results saved to: {output_dir}")
    else:
        logger.info("Eval-only mode: skipping inference")

    time_logger.print_summary()
    time_logger.save_summary()

    if getattr(args, 'inference_only', False):
        logger.info("Inference-only mode: skipping evaluation")
        logger.section("COMPLETED")
        return

    if args.T == 1 and M_values == [1]:
        logger.subsection("Single-Turn Evaluation")
        exp_dir = _exp_dir_for_m(args.output, M_values, 1)
        checkpoint_file = os.path.join(exp_dir, 'checkpoints', 'problems_iter_0.pkl')
        pred_file = resolve_single_turn_pred_file(exp_dir, args.dataset)

        pred_missing = not os.path.exists(pred_file)
        checkpoint_exists = os.path.exists(checkpoint_file)
        pred_stale = (
            checkpoint_exists
            and not pred_missing
            and os.path.getmtime(checkpoint_file) > os.path.getmtime(pred_file)
        )
        if pred_missing or pred_stale:
            if not os.path.exists(checkpoint_file):
                raise FileNotFoundError(
                    f"Missing single-turn checkpoint: {checkpoint_file}"
                )
            if pred_stale:
                logger.info(
                    f"Prediction file is older than checkpoint; re-extracting: {pred_file}"
                )
            extract_checkpoint(
                checkpoint_file,
                pred_file,
                max_candidates=args.K,
                greedy_selection=(
                    "first_valid" if getattr(args, "method", "") == "self-evolve" else "first"
                ),
            )
            logger.info(f"Extracted single-turn results to: {pred_file}")

        with time_logger.time('evaluation'):
            if args.dataset == 'bird':
                from utils.eval.evaluation_bird import run_eval
                run_eval(
                    gold_file=os.path.join(args.data_dir, 'dev.json'),
                    pred_file=pred_file,
                    db_path=args.database_path or os.path.join(args.data_dir, 'database'),
                    mode='all_metrics',
                    save_dir=exp_dir,
                    sampling_num=args.K,
                    limit=args.limit,
                    report_style='single_turn',
                )
            elif args.dataset in ['spider-dev', 'spider-test']:
                from utils.eval.evaluation_spider import run_spider_eval
                gold_file = os.path.join(args.data_dir, 'dev_gold.sql' if args.dataset == 'spider-dev' else 'test_gold.sql')
                table_file = os.path.join(args.data_dir, 'tables.json')
                run_spider_eval(
                    gold_file=gold_file,
                    pred_file=pred_file,
                    db_path=args.database_path or os.path.join(args.data_dir, 'test_database'),
                    table=table_file,
                    mode='all_metrics',
                    save_dir=exp_dir,
                    sampling_num=args.K,
                    limit=args.limit,
                    report_style='single_turn',
                )
    else:
        eval_K_values = build_eval_k_values(args.K)
        eval_config = load_yaml_config(getattr(args, 'config', None))
        bestofk_max_tokens = require_config_int(
            eval_config,
            'evaluation',
            'best_of_k_max_tokens',
            env_name="TTS2_BESTOFK_MAX_TOKENS",
        )
        bestofk_temperature = require_config_float(
            eval_config,
            'evaluation',
            'best_of_k_temperature',
            env_name="TTS2_BESTOFK_TEMPERATURE",
        )
        run_grid_search_evaluation(
            base_dir=args.output,
            dataset=args.dataset,
            data_dir=args.data_dir,
            database_path=args.database_path,
            M_values=M_values,
            T=args.T,
            K_values=eval_K_values,
            logger=logger,
            limit=args.limit,
            num_workers=args.num_workers,
            problem_csv_dir=getattr(args, 'problem_csv_dir', None),
            greedy_selection=(
                "first_valid" if getattr(args, "method", "") == "self-evolve" else "first"
            ),
            best_of_n_context={
                "render_prompt_fn": evolve.render_prompt,
                "critic_llm": getattr(evolve, "critic_llm", None) or getattr(evolve, "llm", None),
                "temperature": bestofk_temperature,
                "max_tokens": bestofk_max_tokens,
                "time_logger": time_logger,
                "llm_logger": getattr(evolve, "llm_logger", None),
            },
        )

    logger.section("COMPLETED")


def _candidate_diversity_key(cand) -> tuple:
    try:
        from memory.score import execution_cluster_key
        key = execution_cluster_key(cand)
        if key is not None:
            return key
    except Exception:
        pass
    sql = (getattr(cand, 'sql', '') or '').strip()
    return ('sql', sql)


def _append_diverse_candidates(
    output: List[Any],
    candidates: Optional[List[Any]],
    max_candidates: int,
    seen_ids: set,
    seen_keys: set,
    duplicate_backfill: List[Any],
) -> None:
    if not candidates:
        return

    for cand in candidates:
        if cand is None:
            continue
        cand_id = id(cand)
        if cand_id in seen_ids:
            continue
        seen_ids.add(cand_id)

        key = _candidate_diversity_key(cand)
        if key in seen_keys:
            duplicate_backfill.append(cand)
            continue

        seen_keys.add(key)
        output.append(cand)
        if len(output) >= max_candidates:
            return


def _ranked_pool_candidates(pool: Any, current_iter: Optional[int]) -> List[Any]:
    if hasattr(pool, 'get_by_iter_leq'):
        try:
            candidates = pool.get_by_iter_leq(current_iter, valid_only=False)
        except Exception:
            candidates = []
    else:
        candidates = []

    if not candidates and hasattr(pool, 'candidates'):
        candidates = [
            c for c in list(pool.candidates)
            if current_iter is None or getattr(c, 'created_iter', 0) <= current_iter
        ]

    candidates = list(candidates or [])
    candidates.sort(
        key=lambda c: (getattr(c, 'utility', float('-inf')), getattr(c, 'created_iter', 0)),
        reverse=True,
    )
    return candidates


def _extract_sqls_and_exec_infos(candidates: Optional[List[Any]]) -> tuple:
    extracted_sqls = []
    exec_infos = []
    for cand in candidates or []:
        sql = cand.sql or extract_sql_from_response(cand.raw_response or '')
        extracted_sqls.append(sql)
        exec_infos.append(cand.exec_info or {})
    return extracted_sqls, exec_infos


def _deduplicate_candidate_sequence(candidates: List[Any], max_candidates: int) -> List[Any]:
    distinct = []
    seen_ids = set()
    seen_keys = set()
    duplicate_backfill: List[Any] = []
    _append_diverse_candidates(
        distinct,
        candidates,
        max_candidates,
        seen_ids,
        seen_keys,
        duplicate_backfill,
    )
    return distinct


def _extend_unique_candidates(output: List[Any], candidates: List[Any], max_candidates: int) -> None:
    """Append candidates by object identity without disturbing existing order."""
    seen_ids = {id(c) for c in output}
    for cand in candidates or []:
        if cand is None:
            continue
        cand_id = id(cand)
        if cand_id in seen_ids:
            continue
        seen_ids.add(cand_id)
        output.append(cand)
        if len(output) >= max_candidates:
            return


def _has_explicit_cluster_ranking(problem: Any) -> bool:
    """Whether checkpoint-level ranking should override pool utility order."""
    if bool(getattr(problem, 'use_cluster_mode', False)):
        return True
    if bool(getattr(problem, 'cluster_no_score', False)):
        return True

    # Backward-compatible inference for older cluster checkpoints that did not
    # serialize use_cluster_mode. Final cluster mode stores one selected greedy
    # candidate and a ranked top_k list whose first element is that selection.
    top_k = list(getattr(problem, 'top_k_candidates', None) or [])
    selected = list(getattr(problem, 'selected_candidates', None) or [])
    return bool(
        top_k
        and len(selected) == 1
        and selected[0] is top_k[0]
        and hasattr(top_k[0], 'cluster_sqls')
    )


def _exec_info_has_result(exec_info: Optional[Dict[str, Any]]) -> bool:
    if not exec_info:
        return False
    return (
        bool(exec_info.get("has_result", False))
        and not bool(exec_info.get("timeout", False))
        and not exec_info.get("error_msg")
        and not exec_info.get("error_message")
    )


def _first_valid_query(sqls: List[str], exec_infos: List[Dict[str, Any]]) -> str:
    for sql, exec_info in zip(sqls, exec_infos):
        if sql and _exec_info_has_result(exec_info):
            return sql
    return next((sql for sql in sqls if sql), "")


def _move_first_valid_within_k(
    pred_sqls_list: List[List[str]],
    raw_exec_infos_list: Optional[List[List[Dict[str, Any]]]],
    k: int,
) -> tuple[List[List[str]], Optional[List[List[Dict[str, Any]]]]]:
    """Move the first executable candidate inside top-k to rank 0 per problem."""
    if raw_exec_infos_list is None:
        return pred_sqls_list, raw_exec_infos_list

    reordered_sqls_list = []
    reordered_infos_list = []
    for q_idx, sqls in enumerate(pred_sqls_list):
        infos = raw_exec_infos_list[q_idx] if q_idx < len(raw_exec_infos_list) else []
        sqls_q = list(sqls or [])
        infos_q = list(infos or [])
        window = min(k, len(sqls_q), len(infos_q))
        first_valid_idx = next(
            (idx for idx in range(window) if _exec_info_has_result(infos_q[idx])),
            None,
        )
        if first_valid_idx is not None and first_valid_idx != 0:
            sql_item = sqls_q.pop(first_valid_idx)
            sqls_q.insert(0, sql_item)
            info_item = infos_q.pop(first_valid_idx)
            infos_q.insert(0, info_item)
        reordered_sqls_list.append(sqls_q)
        reordered_infos_list.append(infos_q)

    return reordered_sqls_list, reordered_infos_list


def extract_checkpoint(
    checkpoint_file: str,
    output_file: str,
    max_candidates: int = 16,
    greedy_selection: str = "first",
):
    """
    Extract candidates from checkpoint to JSON (for evaluation).

    Args:
        checkpoint_file: Path to checkpoint pickle file
        output_file: Path to output JSON file
        max_candidates: Maximum number of candidates to extract (should be max(K_values))
    """
    with open(checkpoint_file, 'rb') as f:
        problems = pickle.load(f)

    results = []
    for problem in problems:
        pool = problem.pool
        if pool is None:
            continue

        # Get metadata from pool
        problem_idx = pool.problem_meta.get('global_problem_idx', getattr(problem, 'global_problem_idx', None))
        db_id = pool.problem_meta.get('db_id', problem.db_id)
        question = pool.problem_meta.get('question', problem.question)
        gold_sql = pool.problem_meta.get('gold_sql', problem.gold_sql)
        schema = getattr(problem, 'schema', '') or pool.problem_meta.get('schema', '')
        hint = pool.problem_meta.get('hint', getattr(problem, 'hint', ''))

        current_iter = getattr(pool, 'current_iter', None)
        ranked_candidates = _ranked_pool_candidates(pool, current_iter)
        explicit_cluster_ranking = _has_explicit_cluster_ranking(problem)

        # Raw top-K: strict utility order, no result/SQL deduplication.
        raw_candidates = []
        if explicit_cluster_ranking:
            raw_candidates = list(getattr(problem, 'top_k_candidates', None) or [])
            _extend_unique_candidates(raw_candidates, ranked_candidates, max_candidates)
        elif hasattr(pool, 'get_top_k'):
            try:
                raw_candidates = pool.get_top_k(
                    max_candidates,
                    t=current_iter,
                    valid_only=False,
                    deduplicate_results=False,
                )
            except Exception:
                raw_candidates = []
        if not raw_candidates:
            raw_candidates = ranked_candidates
        if not raw_candidates:
            raw_candidates = list(getattr(problem, 'top_k_candidates', None) or [])
            raw_candidates.sort(
                key=lambda c: (getattr(c, 'utility', float('-inf')), getattr(c, 'created_iter', 0)),
                reverse=True,
            )
        raw_candidates = raw_candidates[:max_candidates]

        # Distinct top-K must use the same ranking policy as raw top-K.  In
        # non-cluster mode, Pool.get_top_k applies variant-specific knobs such
        # as topk_tiebreak and new_candidate_utility_margin; using the bare
        # utility sort here makes pass@K incomparable with greedy for those
        # variants.
        distinct_candidates = []
        if explicit_cluster_ranking:
            distinct_candidates = _deduplicate_candidate_sequence(raw_candidates, max_candidates)
        elif hasattr(pool, 'get_top_k'):
            try:
                distinct_candidates = pool.get_top_k(
                    max_candidates,
                    t=current_iter,
                    valid_only=False,
                    deduplicate_results=True,
                )
            except Exception:
                distinct_candidates = []
        if not distinct_candidates:
            distinct_candidates = _deduplicate_candidate_sequence(ranked_candidates, max_candidates)
        if not distinct_candidates:
            distinct_candidates = _deduplicate_candidate_sequence(raw_candidates, max_candidates)

        extracted_sqls, exec_infos = _extract_sqls_and_exec_infos(raw_candidates)
        distinct_sqls, distinct_exec_infos = _extract_sqls_and_exec_infos(distinct_candidates)

        if greedy_selection == "first_valid":
            query = _first_valid_query(extracted_sqls, exec_infos)
        else:
            query = next((sql for sql in extracted_sqls if sql), "")

        results.append({
            'problem_idx': problem_idx,
            'db_id': db_id,
            'question': question,
            'schema': schema,
            'hint': hint,
            'query': query,
            'pred_sqls': extracted_sqls,
            'exec_infos': exec_infos,
            'pred_sqls_distinct': distinct_sqls,
            'exec_infos_distinct': distinct_exec_infos,
            'gold_sql': gold_sql,
        })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, separators=(',', ':'))


def _load_gold_data(dataset: str, data_dir: str, database_path: Optional[str], limit: Optional[int]):
    """Load gold data for evaluation (dataset-specific)."""
    if dataset == 'bird':
        gold_file = os.path.join(data_dir, 'dev.json')
        db_path = database_path or os.path.join(data_dir, 'database')

        with open(gold_file) as f:
            gold_data = json.load(f)

        if limit is not None and limit > 0:
            gold_data = gold_data[:limit]

        db_files = [
            os.path.join(db_path, data["db_id"], data["db_id"] + ".sqlite")
            for data in gold_data
        ]
        gold_sqls = [data["SQL"] for data in gold_data]

    elif dataset == 'spider-test':
        gold_file = os.path.join(data_dir, 'test_gold.sql')
        db_path = database_path or os.path.join(data_dir, 'test_database')

        with open(gold_file) as f:
            gold_lines = f.readlines()

        if limit is not None and limit > 0:
            gold_lines = gold_lines[:limit]

        gold_sqls = [line.split("\t")[0].strip() for line in gold_lines]
        db_ids = [line.split("\t")[1].strip() for line in gold_lines]
        db_files = [os.path.join(db_path, db_id, db_id + ".sqlite") for db_id in db_ids]

    else:  # spider-dev
        gold_file = os.path.join(data_dir, 'dev_gold.sql')
        db_path = database_path or os.path.join(data_dir, 'database')

        with open(gold_file) as f:
            gold_lines = f.readlines()

        if limit is not None and limit > 0:
            gold_lines = gold_lines[:limit]

        gold_sqls = [line.split("\t")[0].strip() for line in gold_lines]
        db_ids = [line.split("\t")[1].strip() for line in gold_lines]
        db_files = [os.path.join(db_path, db_id, db_id + ".sqlite") for db_id in db_ids]

    return db_files, gold_sqls, gold_file, db_path


def _load_pred_data(pred_file: str, limit: Optional[int], include_records: bool = False):
    """Load prediction data from JSON file."""
    with open(pred_file) as f:
        pred_results = json.load(f)

    def _numeric_problem_idx(record):
        try:
            return int(record.get("problem_idx"))
        except (TypeError, ValueError):
            return None

    problem_indices = [_numeric_problem_idx(record) for record in pred_results]
    if problem_indices and all(idx is not None for idx in problem_indices):
        pred_results = [
            record for _idx, record in sorted(
                zip(problem_indices, pred_results),
                key=lambda item: item[0],
            )
        ]

    if limit is not None and limit > 0:
        pred_results = pred_results[:limit]

    pred_sql_key = "pred_sqls" if pred_results and "pred_sqls" in pred_results[0] else "responses"
    pred_sqls_list = [res.get(pred_sql_key, []) for res in pred_results]

    # Extract cached exec_infos if available. Keep the raw list for CSV export
    # even when it is not strong enough to skip evaluator re-execution.
    raw_exec_infos_list = None
    exec_infos_list = None
    if pred_results and "exec_infos" in pred_results[0]:
        raw_exec_infos_list = [res.get("exec_infos", []) for res in pred_results]
        exec_infos_list = _usable_cached_exec_infos(raw_exec_infos_list, pred_sqls_list)

    questions = [res.get("question", "") for res in pred_results]
    if include_records:
        return pred_sqls_list, exec_infos_list, raw_exec_infos_list, questions, pred_results
    return pred_sqls_list, exec_infos_list, raw_exec_infos_list, questions


def _record_sql_exec_lists(
    pred_records: List[Dict[str, Any]],
    sql_key: str,
    exec_key: str,
) -> tuple:
    sqls_list = [res.get(sql_key, res.get("pred_sqls", res.get("responses", []))) for res in pred_records]
    raw_exec_infos_list = [res.get(exec_key, res.get("exec_infos", [])) for res in pred_records]
    exec_infos_list = _usable_cached_exec_infos(raw_exec_infos_list, sqls_list)
    return sqls_list, exec_infos_list, raw_exec_infos_list


def _usable_cached_exec_infos(
    exec_infos_list: Optional[List[List[Dict[str, Any]]]],
    sqls_list: Optional[List[List[str]]] = None,
):
    if not exec_infos_list:
        return None
    if sqls_list is not None:
        if len(exec_infos_list) != len(sqls_list):
            return None
        for infos, sqls in zip(exec_infos_list, sqls_list):
            if len(infos or []) < len(sqls or []):
                return None
    has_valid_cache = any(
        infos and any(info.get('result') is not None for info in infos)
        for infos in exec_infos_list
    )
    return exec_infos_list if has_valid_cache else None


def _csv_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return json.dumps(str(value), ensure_ascii=False)


def _numeric_or_none(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    return None


def _first_numeric(mapping: Dict[str, Any], keys: List[str]) -> Optional[float]:
    for key in keys:
        value = _numeric_or_none(mapping.get(key))
        if value is not None:
            return value
    return None


def _format_exec_payload(
    raw_exec_info: Optional[Dict[str, Any]] = None,
    eval_exec_result: Optional[Dict[str, Any]] = None,
) -> str:
    payload: Dict[str, Any] = {}
    if raw_exec_info:
        for key in (
            "syntax_valid",
            "has_result",
            "timeout",
            "num_rows",
            "row_count",
            "error_msg",
            "error_message",
        ):
            if key in raw_exec_info:
                payload[key] = raw_exec_info.get(key)
        if raw_exec_info.get("result_hash") is not None:
            payload["result_hash"] = raw_exec_info.get("result_hash")
        result = raw_exec_info.get("result")
        if result is None and eval_exec_result:
            result = eval_exec_result.get("query_result")
        payload["result"] = _serialize_query_result(result)
    elif eval_exec_result:
        payload["valid"] = bool(eval_exec_result.get("valid"))
        payload["result"] = _serialize_query_result(eval_exec_result.get("query_result"))

    return _csv_json(payload)


def _get_eval_exec_result(payload: Optional[Dict[str, Any]], q_idx: int, cand_idx: Optional[int]):
    if payload is None or cand_idx is None:
        return None
    per_question = payload.get("results", {}).get("per_question_exec_results", [])
    if q_idx >= len(per_question) or cand_idx >= len(per_question[q_idx]):
        return None
    return per_question[q_idx][cand_idx]


def _get_raw_exec_info(payload: Optional[Dict[str, Any]], q_idx: int, cand_idx: Optional[int]):
    if payload is None or cand_idx is None:
        return None
    exec_infos = payload.get("raw_exec_infos_list")
    if not exec_infos or q_idx >= len(exec_infos) or cand_idx >= len(exec_infos[q_idx]):
        return None
    return exec_infos[q_idx][cand_idx]


def _get_correct(payload: Optional[Dict[str, Any]], q_idx: int, cand_idx: Optional[int], mode: str = "strict") -> bool:
    if payload is None or cand_idx is None:
        return False
    correctness = payload.get("results", {}).get("per_question_correctness_by_mode", {}).get(mode, [])
    if q_idx >= len(correctness) or cand_idx >= len(correctness[q_idx]):
        return False
    return bool(correctness[q_idx][cand_idx])


def _select_greedy(payload: Optional[Dict[str, Any]], q_idx: int) -> Dict[str, Any]:
    if payload is None:
        return {"index": None, "pred": "", "correct": False, "exec_result": ""}
    sqls = payload.get("pred_sqls_list", [])
    sqls_q = sqls[q_idx] if q_idx < len(sqls) else []
    cand_idx = 0 if sqls_q else None
    return {
        "index": cand_idx,
        "pred": sqls_q[0] if cand_idx is not None else "",
        "correct": _get_correct(payload, q_idx, cand_idx, mode="strict"),
        "exec_result": _format_exec_payload(
            _get_raw_exec_info(payload, q_idx, cand_idx),
            _get_eval_exec_result(payload, q_idx, cand_idx),
        ),
    }


def _select_majority(payload: Optional[Dict[str, Any]], q_idx: int, K: int) -> Dict[str, Any]:
    if payload is None:
        return {"index": None, "pred": "", "correct": False, "exec_result": ""}

    results = payload.get("results", {})
    per_question_exec = results.get("per_question_exec_results", [])
    if q_idx >= len(per_question_exec):
        return {"index": None, "pred": "", "correct": False, "exec_result": ""}

    exec_results_q = per_question_exec[q_idx][:K]
    groups: List[Dict[str, Any]] = []
    for cand_idx, exec_result in enumerate(exec_results_q):
        if not exec_result.get("valid"):
            continue
        query_result = exec_result.get("query_result")
        matched = None
        for group in groups:
            if compare_results(query_result, group["result"], permute_columns=False):
                matched = group
                break
        if matched is None:
            groups.append({
                "votes": 1,
                "index": cand_idx,
                "result": query_result,
            })
        else:
            matched["votes"] += 1

    if not groups:
        return {"index": None, "pred": "", "correct": False, "exec_result": ""}

    best = max(groups, key=lambda item: item["votes"])
    best_idx = best["index"]
    gold_exec_results = results.get("gold_exec_results", [])
    gold_result = (
        gold_exec_results[q_idx].get("query_result")
        if q_idx < len(gold_exec_results) and gold_exec_results[q_idx].get("valid")
        else None
    )
    correct = (
        gold_result is not None
        and compare_results(best["result"], gold_result, permute_columns=False)
    )

    sqls = payload.get("pred_sqls_list", [])
    sqls_q = sqls[q_idx] if q_idx < len(sqls) else []
    return {
        "index": best_idx,
        "pred": sqls_q[best_idx] if best_idx < len(sqls_q) else "",
        "correct": bool(correct),
        "exec_result": _format_exec_payload(
            _get_raw_exec_info(payload, q_idx, best_idx),
            _get_eval_exec_result(payload, q_idx, best_idx),
        ),
    }


def _select_first_correct(payload: Optional[Dict[str, Any]], q_idx: int, K: int) -> Dict[str, Any]:
    """Select the first strict-correct candidate inside top-K for oracle pass@K inspection."""
    if payload is None:
        return {"index": "", "pred": "", "correct": False}

    sqls = payload.get("pred_sqls_list", [])
    sqls_q = sqls[q_idx] if q_idx < len(sqls) else []
    for cand_idx, pred in enumerate(sqls_q[:K]):
        if _get_correct(payload, q_idx, cand_idx, mode="strict"):
            return {
                "index": cand_idx,
                "pred": pred,
                "correct": True,
            }

    return {"index": "", "pred": "", "correct": False}


def _resolve_pred_config(
    base_dir: str,
    dataset: str,
    M_values: List[int],
    preferred_M: int,
    preferred_T: int,
) -> Optional[Dict[str, Any]]:
    m_candidates = []
    for m_value in [preferred_M] + list(M_values):
        if m_value in M_values and m_value not in m_candidates:
            m_candidates.append(m_value)

    t_candidates = list(range(max(1, preferred_T), 0, -1))
    for M in m_candidates:
        exp_dir = _exp_dir_for_m(base_dir, M_values, M)
        for t in t_candidates:
            pred_file = os.path.join(exp_dir, f"{dataset}_T{t}_results.json")
            if os.path.exists(pred_file):
                return {
                    "M": M,
                    "T": t,
                    "pred_file": pred_file,
                    "exp_dir": exp_dir,
                }
    return None


def _evaluate_payload(
    config: Optional[Dict[str, Any]],
    *,
    db_files: List[str],
    gold_sqls: List[str],
    K: int,
    num_workers: int,
    cached_gold_results: List[Dict[str, Any]],
    limit: Optional[int],
    greedy_selection: str = "first",
) -> Optional[Dict[str, Any]]:
    if not config:
        return None

    pred_sqls_list, exec_infos_list, raw_exec_infos_list, questions, pred_records = _load_pred_data(
        config["pred_file"],
        limit,
        include_records=True,
    )
    if greedy_selection == "first_valid":
        pred_sqls_list, raw_exec_infos_list = _move_first_valid_within_k(
            pred_sqls_list,
            raw_exec_infos_list,
            K,
        )
        exec_infos_list = _usable_cached_exec_infos(raw_exec_infos_list, pred_sqls_list)
    results = run_all_metrics(
        db_files=db_files,
        pred_sqls_list=pred_sqls_list,
        gold_sqls=gold_sqls,
        sampling_num=K,
        num_cpus=num_workers,
        timeout=DEFAULT_TIMEOUT,
        cached_exec_results=exec_infos_list,
        cached_gold_results=cached_gold_results,
    )
    payload = dict(config)
    payload.update({
        "K": K,
        "pred_sqls_list": pred_sqls_list,
        "raw_exec_infos_list": raw_exec_infos_list,
        "questions": questions,
        "pred_records": pred_records,
        "results": results,
    })
    return payload


def _load_checkpoint_problems(
    base_dir: str,
    M_values: List[int],
    M: int,
    T_value: int,
) -> List[Any]:
    exp_dir = _exp_dir_for_m(base_dir, M_values, M)
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    target_iter = max(0, T_value - 1)
    for iteration in range(target_iter, -1, -1):
        checkpoint_file = os.path.join(checkpoint_dir, f"problems_iter_{iteration}.pkl")
        if os.path.exists(checkpoint_file):
            with open(checkpoint_file, "rb") as f:
                return pickle.load(f)
    return []


def _token_totals_for_problem(problem: Any, T_value: int) -> Dict[str, Any]:
    pool = getattr(problem, "pool", None)
    if pool is None:
        return {"input_tokens": "", "output_tokens": ""}

    try:
        candidates = pool.get_by_iter_leq(max(0, T_value - 1), valid_only=False)
    except Exception:
        candidates = list(getattr(pool, "candidates", []) or [])

    input_tokens = 0.0
    output_tokens = 0.0
    saw_input = False
    saw_output = False
    seen_input_requests = set()

    for cand in candidates:
        meta = getattr(cand, "llm_metadata", None) or {}
        input_count = _first_numeric(
            meta,
            ["input_token_count", "prompt_token_count", "infill_token_count"],
        )
        if input_count is not None:
            request_key = meta.get("request_id")
            if request_key is None:
                request_key = (
                    meta.get("iteration"),
                    meta.get("phase"),
                    meta.get("prompt_idx"),
                    meta.get("group_idx"),
                )
            if request_key not in seen_input_requests:
                input_tokens += input_count
                saw_input = True
                seen_input_requests.add(request_key)

        output_count = _first_numeric(
            meta,
            ["output_token_count", "completion_token_count"],
        )
        if output_count is not None:
            output_tokens += output_count
            saw_output = True

    return {
        "input_tokens": int(input_tokens) if saw_input and input_tokens.is_integer() else (input_tokens if saw_input else ""),
        "output_tokens": int(output_tokens) if saw_output and output_tokens.is_integer() else (output_tokens if saw_output else ""),
    }


def _token_totals_by_problem(
    base_dir: str,
    M_values: List[int],
    payload: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if payload is None:
        return []
    problems = _load_checkpoint_problems(
        base_dir=base_dir,
        M_values=M_values,
        M=payload["M"],
        T_value=payload["T"],
    )
    return [_token_totals_for_problem(problem, payload["T"]) for problem in problems]


def _write_requested_problem_csv(
    output_files: List[str],
    *,
    dataset: str,
    base_dir: str,
    M_values: List[int],
    target_payload: Optional[Dict[str, Any]],
    t1_payload: Optional[Dict[str, Any]],
    gold_sqls: List[str],
    cached_gold_results: List[Dict[str, Any]],
    logger: Optional[Any] = None,
):
    """Write the requested per-problem sidecar CSV."""
    if target_payload is None and t1_payload is None:
        return

    target_tokens = _token_totals_by_problem(base_dir, M_values, target_payload)
    t1_tokens = _token_totals_by_problem(base_dir, M_values, t1_payload)

    questions = []
    if target_payload:
        questions = target_payload.get("questions", [])
    if not questions and t1_payload:
        questions = t1_payload.get("questions", [])

    num_q = max(
        len(gold_sqls),
        len(questions),
        target_payload.get("results", {}).get("num_questions", 0) if target_payload else 0,
        t1_payload.get("results", {}).get("num_questions", 0) if t1_payload else 0,
    )

    rows = []
    for q_idx in range(num_q):
        target_greedy = _select_greedy(target_payload, q_idx)
        target_oracle = (
            _select_first_correct(target_payload, q_idx, target_payload["K"])
            if target_payload else {"index": "", "pred": "", "correct": False}
        )
        t1_greedy = _select_greedy(t1_payload, q_idx)
        t1_maj = _select_majority(t1_payload, q_idx, t1_payload["K"]) if t1_payload else {
            "pred": "",
            "correct": False,
        }

        target_tok = target_tokens[q_idx] if q_idx < len(target_tokens) else {}
        t1_tok = t1_tokens[q_idx] if q_idx < len(t1_tokens) else {}

        rows.append({
            "problem_idx": q_idx,
            "problem": questions[q_idx] if q_idx < len(questions) else "",
            "gt": gold_sqls[q_idx] if q_idx < len(gold_sqls) else "",
            "greedy_correct": target_greedy["correct"],
            "greedy_pred": target_greedy["pred"],
            "oracle_pass_correct": target_oracle["correct"],
            "oracle_pass_first_correct_idx": target_oracle["index"],
            "oracle_pass_first_correct_pred": target_oracle["pred"],
            "t1_maj_correct": t1_maj["correct"],
            "t1_maj_pred": t1_maj["pred"],
            "t1_greedy_correct": t1_greedy["correct"],
            "t1_greedy_pred": t1_greedy["pred"],
            "input_tokens": target_tok.get("input_tokens", ""),
            "output_tokens": target_tok.get("output_tokens", ""),
            "t1_input_tokens": t1_tok.get("input_tokens", ""),
            "t1_output_tokens": t1_tok.get("output_tokens", ""),
        })

    deduped_files = []
    for output_file in output_files:
        if output_file and output_file not in deduped_files:
            deduped_files.append(output_file)

    fields = list(rows[0].keys()) if rows else []
    for output_file in deduped_files:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        if logger:
            logger.info(f"  Per-problem CSV: {output_file}")


def _compact_existing_problem_csv(
    source_file: str,
    output_files: List[str],
    logger: Optional[Any] = None,
) -> bool:
    """Rewrite an existing verbose per-problem CSV with the compact schema."""
    if not source_file or not os.path.exists(source_file):
        return False

    with open(source_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        source_rows = list(reader)

    def pick(row: Dict[str, str], *names: str) -> str:
        for name in names:
            value = row.get(name, "")
            if value != "":
                return value
        return ""

    rows = []
    for idx, row in enumerate(source_rows):
        rows.append({
            "problem_idx": pick(row, "problem_idx") or str(idx),
            "problem": pick(row, "problem", "question"),
            "gt": pick(row, "gt", "gold_sql"),
            "greedy_correct": pick(
                row,
                "greedy_correct",
                "t3_m4_kmax_greedy_correct",
                "greedy_correct_strict",
            ),
            "greedy_pred": pick(
                row,
                "greedy_pred",
                "t3_m4_kmax_greedy_pred",
            ),
            "oracle_pass_correct": pick(
                row,
                "oracle_pass_correct",
                "pass_correct_strict",
            ),
            "oracle_pass_first_correct_idx": pick(row, "oracle_pass_first_correct_idx"),
            "oracle_pass_first_correct_pred": pick(
                row,
                "oracle_pass_first_correct_pred",
                "pass_pred_strict",
            ),
            "t1_maj_correct": pick(
                row,
                "t1_maj_correct",
                "t1_maj16_correct",
                "maj_correct_strict",
            ),
            "t1_maj_pred": pick(
                row,
                "t1_maj_pred",
                "t1_maj16_pred",
                "maj_pred_strict",
            ),
            "t1_greedy_correct": pick(row, "t1_greedy_correct"),
            "t1_greedy_pred": pick(row, "t1_greedy_pred"),
            "input_tokens": pick(row, "input_tokens"),
            "output_tokens": pick(row, "output_tokens"),
            "t1_input_tokens": pick(row, "t1_input_tokens"),
            "t1_output_tokens": pick(row, "t1_output_tokens"),
        })

    deduped_files = []
    for output_file in output_files:
        if output_file and output_file not in deduped_files:
            deduped_files.append(output_file)

    fields = list(rows[0].keys()) if rows else [
        "problem_idx",
        "problem",
        "gt",
        "greedy_correct",
        "greedy_pred",
        "oracle_pass_correct",
        "oracle_pass_first_correct_idx",
        "oracle_pass_first_correct_pred",
        "t1_maj_correct",
        "t1_maj_pred",
        "t1_greedy_correct",
        "t1_greedy_pred",
        "input_tokens",
        "output_tokens",
        "t1_input_tokens",
        "t1_output_tokens",
    ]
    for output_file in deduped_files:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        if logger:
            logger.info(f"  Per-problem CSV: {output_file}")

    if logger:
        logger.info(f"  Compacted from: {source_file}")
    return True


def _compact_existing_problem_csv_only(
    *,
    base_dir: str,
    dataset: str,
    M_values: List[int],
    T: int,
    K_values: List[int],
    problem_csv_dir: Optional[str],
    logger: Optional[Any] = None,
) -> bool:
    target_K = max(K_values) if K_values else 16
    preferred_target_M = 4 if 4 in M_values else M_values[-1]
    preferred_target_T = 3 if T >= 3 else T
    exp_dir = _exp_dir_for_m(base_dir, M_values, preferred_target_M)
    old_filename = (
        f"{dataset}_T{preferred_target_T}_M{preferred_target_M}_"
        f"K{target_K}_problems.csv"
    )

    source_candidates = [
        os.path.join(exp_dir, old_filename),
        os.path.join(base_dir, old_filename),
    ]
    if problem_csv_dir:
        source_candidates.append(os.path.join(problem_csv_dir, old_filename))

    source_file = next((path for path in source_candidates if os.path.exists(path)), "")
    if not source_file:
        if logger:
            logger.warning(f"  CSV-only compact skipped: no existing {old_filename}")
        return False

    output_files = [
        os.path.join(exp_dir, "problems.csv"),
        os.path.join(base_dir, "problems.csv"),
    ]
    if problem_csv_dir:
        output_files.append(os.path.join(problem_csv_dir, "problems.csv"))
    return _compact_existing_problem_csv(source_file, output_files, logger=logger)


def run_grid_search_evaluation(
    base_dir: str,
    dataset: str,
    data_dir: str,
    database_path: Optional[str],
    M_values: List[int],
    T: int,
    K_values: Optional[List[int]] = None,
    logger: Optional[Any] = None,
    limit: Optional[int] = None,
    num_workers: int = DEFAULT_NUM_WORKERS,
    problem_csv_dir: Optional[str] = None,
    greedy_selection: str = "first",
    best_of_n_context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Run grid search evaluation on all checkpoints.

    Args:
        base_dir: Base output directory
        dataset: Dataset name (bird, spider-dev, spider-test)
        data_dir: Dataset directory
        database_path: Database path
        M_values: List of M values used
        T: Total number of iterations
        K_values: List of K values to evaluate
        logger: Progress logger
        limit: Limit samples for evaluation

    Returns:
        List of result dictionaries
    """
    if logger:
        logger.subsection("Grid Search Evaluation")

    if K_values is None:
        K_values = [16, 8, 4]

    metric_ks = sorted(set(K_values), reverse=True)

    if _env_flag("TTS2_PROBLEM_CSV_ONLY", default=False):
        _compact_existing_problem_csv_only(
            base_dir=base_dir,
            dataset=dataset,
            M_values=M_values,
            T=T,
            K_values=K_values,
            problem_csv_dir=problem_csv_dir,
            logger=logger,
        )
        return []

    # Phase 1: Load gold data and preload gold SQL execution results.
    if logger:
        logger.info("Phase 1: Loading gold data and preloading gold SQL execution results...")

    db_files, gold_sqls, gold_file, db_path = _load_gold_data(
        dataset, data_dir, database_path, limit
    )

    if logger:
        logger.info(f"  Loaded {len(gold_sqls)} gold samples")

    cached_gold_results = load_or_execute_gold_results(
        dataset=dataset,
        db_files=db_files,
        gold_sqls=gold_sqls,
        num_workers=num_workers,
        timeout=DEFAULT_TIMEOUT,
        logger=logger,
    )

    if logger:
        valid_count = sum(1 for r in cached_gold_results if r.get('valid'))
        logger.info(f"  Gold SQL results ready: {valid_count}/{len(gold_sqls)} valid")

    # Phase 2: Extract all iterations from checkpoints
    if logger:
        logger.info("Phase 2: Extracting iterations from checkpoints...")

    max_K = max(K_values)

    for M in M_values:
        exp_dir = _exp_dir_for_m(base_dir, M_values, M)
        _merge_chunk_checkpoints(exp_dir, T, logger=logger)
        checkpoint_dir = os.path.join(exp_dir, 'checkpoints')

        # Find the last available checkpoint
        last_available_iter = -1
        for t in range(T):
            checkpoint_file = os.path.join(checkpoint_dir, f'problems_iter_{t}.pkl')
            if os.path.exists(checkpoint_file):
                last_available_iter = t

        if last_available_iter < 0:
            if logger:
                logger.warning(f"M={M}: No checkpoints found in {checkpoint_dir}")
            continue

        # Extract all iterations
        for t in range(T):
            checkpoint_file = os.path.join(checkpoint_dir, f'problems_iter_{t}.pkl')
            output_file = os.path.join(exp_dir, f'{dataset}_T{t+1}_results.json')

            if not os.path.exists(checkpoint_file):
                if t > last_available_iter:
                    checkpoint_file = os.path.join(checkpoint_dir, f'problems_iter_{last_available_iter}.pkl')
                    if logger:
                        logger.info(f"  M={M}, T={t+1}: Using iter_{last_available_iter}.pkl (early stopped)")
                else:
                    continue

            try:
                extract_checkpoint(
                    checkpoint_file,
                    output_file,
                    max_candidates=max_K,
                    greedy_selection=greedy_selection,
                )
                if logger and t <= last_available_iter:
                    logger.info(f"  M={M}, T={t+1}: Extracted from iter_{t}.pkl")
            except Exception as e:
                if logger:
                    logger.warning(f"  M={M}, T={t+1}: Failed to extract - {e}")

    # Phase 3: Evaluate all (T, M, K) configurations
    if logger:
        logger.info("Phase 3: Evaluating all configurations...")

    results_csv_map = {
        'strict': os.path.join(base_dir, 'grid_search_results_strict.csv'),
        'permute': os.path.join(base_dir, 'grid_search_results_permute.csv'),
    }
    all_results_by_mode = {
        'strict': [],
        'permute': [],
    }
    best_of_n_available = bool(
        best_of_n_context
        and best_of_n_context.get("render_prompt_fn")
        and best_of_n_context.get("critic_llm")
    )
    if logger:
        if best_of_n_available:
            logger.info(
                "  Best-of-K rerank enabled: writing greedy(utility), greedy(bestofK_topk), and greedy(bestofK_distinct)"
            )
            logger.info("  Best-of-K rerank scope: K=16 only, T in {1, max(T)}")
        else:
            logger.info("  Best-of-K rerank unavailable: greedy(bestofK_topk/distinct) will be N/A")

    for M in M_values:
        exp_dir = _exp_dir_for_m(base_dir, M_values, M)

        for t in range(1, T + 1):
            pred_file = os.path.join(exp_dir, f'{dataset}_T{t}_results.json')

            if not os.path.exists(pred_file):
                continue

            pred_sqls_list, exec_infos_list, raw_exec_infos_list, questions, pred_records = _load_pred_data(
                pred_file,
                limit,
                include_records=True,
            )
            distinct_pred_sqls_list, distinct_exec_infos_list, raw_distinct_exec_infos_list = _record_sql_exec_lists(
                pred_records,
                "pred_sqls_distinct",
                "exec_infos_distinct",
            )

            for K in K_values:
                try:
                    eval_pred_sqls_list = pred_sqls_list
                    eval_raw_exec_infos_list = raw_exec_infos_list
                    eval_distinct_pred_sqls_list = distinct_pred_sqls_list
                    eval_raw_distinct_exec_infos_list = raw_distinct_exec_infos_list
                    if greedy_selection == "first_valid":
                        eval_pred_sqls_list, eval_raw_exec_infos_list = _move_first_valid_within_k(
                            pred_sqls_list,
                            raw_exec_infos_list,
                            K,
                        )
                        eval_distinct_pred_sqls_list, eval_raw_distinct_exec_infos_list = _move_first_valid_within_k(
                            distinct_pred_sqls_list,
                            raw_distinct_exec_infos_list,
                            K,
                        )

                    utility_topk_results = run_all_metrics(
                        db_files=db_files,
                        pred_sqls_list=eval_pred_sqls_list,
                        gold_sqls=gold_sqls,
                        sampling_num=K,
                        num_cpus=num_workers,
                        timeout=DEFAULT_TIMEOUT,
                        cached_exec_results=_usable_cached_exec_infos(
                            eval_raw_exec_infos_list,
                            eval_pred_sqls_list,
                        ),
                        cached_gold_results=cached_gold_results,
                    )
                    utility_distinct_results = run_all_metrics(
                        db_files=db_files,
                        pred_sqls_list=eval_distinct_pred_sqls_list,
                        gold_sqls=gold_sqls,
                        sampling_num=K,
                        num_cpus=num_workers,
                        timeout=DEFAULT_TIMEOUT,
                        cached_exec_results=_usable_cached_exec_infos(
                            eval_raw_distinct_exec_infos_list,
                            eval_distinct_pred_sqls_list,
                        ),
                        cached_gold_results=cached_gold_results,
                    )

                    bestofk_results_by_name = {}
                    should_rerank_bestofk = best_of_n_available and K == 16 and t in {1, T}
                    if should_rerank_bestofk:
                        from base.critic import rerank_best_of_n_candidates
                        rerank_jobs = [
                            ("topk", eval_pred_sqls_list, eval_raw_exec_infos_list, True),
                            ("distinct", eval_distinct_pred_sqls_list, eval_raw_distinct_exec_infos_list, True),
                        ]
                        for rerank_name, rerank_sqls, rerank_infos, include_schema in rerank_jobs:
                            try:
                                reranked = rerank_best_of_n_candidates(
                                    pred_records=pred_records,
                                    pred_sqls_list=rerank_sqls,
                                    raw_exec_infos_list=rerank_infos,
                                    render_prompt_fn=best_of_n_context["render_prompt_fn"],
                                    critic_llm=best_of_n_context["critic_llm"],
                                    K=K,
                                    temperature=float(best_of_n_context["temperature"]),
                                    max_tokens=int(best_of_n_context["max_tokens"]),
                                    logger=logger,
                                    time_logger=best_of_n_context.get("time_logger"),
                                    llm_logger=best_of_n_context.get("llm_logger"),
                                    iteration=t - 1,
                                    candidate_source=rerank_name,
                                    include_schema=include_schema,
                                )
                                reranked_results = run_all_metrics(
                                    db_files=db_files,
                                    pred_sqls_list=reranked["pred_sqls_list"],
                                    gold_sqls=gold_sqls,
                                    sampling_num=K,
                                    num_cpus=num_workers,
                                    timeout=DEFAULT_TIMEOUT,
                                    cached_exec_results=_usable_cached_exec_infos(reranked.get("exec_infos_list")),
                                    cached_gold_results=cached_gold_results,
                                )
                                bestofk_results_by_name[rerank_name] = reranked_results
                            except Exception as rerank_exc:
                                if logger:
                                    logger.warning(
                                        f"  T={t}, M={M}, K={K}: BestOfK({rerank_name}) failed - {rerank_exc}"
                                    )

                    num_q = utility_topk_results.get('num_questions', len(questions))

                    for mode_name in ['strict', 'permute']:
                        topk_metrics = get_metrics_for_mode(utility_topk_results, mode_name)
                        distinct_metrics = get_metrics_for_mode(utility_distinct_results, mode_name)
                        bestofk_topk_metrics = (
                            get_metrics_for_mode(bestofk_results_by_name.get("topk"), mode_name)
                            if bestofk_results_by_name.get("topk") is not None else {}
                        )
                        bestofk_distinct_metrics = (
                            get_metrics_for_mode(bestofk_results_by_name.get("distinct"), mode_name)
                            if bestofk_results_by_name.get("distinct") is not None else {}
                        )
                        result = {
                            'T': t, 'M': M, 'K': K,
                            'greedy(utility)': topk_metrics.get('greedy', 'N/A'),
                            'greedy(bestofK_topk)': bestofk_topk_metrics.get('greedy', 'N/A'),
                            'greedy(bestofK_distinct)': bestofk_distinct_metrics.get('greedy', 'N/A'),
                            'success': True,
                        }
                        for k_val in metric_ks:
                            result[f'avg@{k_val}_topk'] = (
                                topk_metrics.get(f'avg_at_{k_val}', 'N/A')
                                if K >= k_val else 'N/A'
                            )
                            result[f'avg@{k_val}_distinct'] = (
                                distinct_metrics.get(f'avg_at_{k_val}', 'N/A')
                                if K >= k_val else 'N/A'
                            )
                            result[f'maj@{k_val}_topk'] = (
                                topk_metrics.get(f'major_voting_{k_val}', 'N/A')
                                if K >= k_val else 'N/A'
                            )
                            result[f'maj@{k_val}_distinct'] = (
                                distinct_metrics.get(f'major_voting_{k_val}', 'N/A')
                                if K >= k_val else 'N/A'
                            )
                            result[f'pass@{k_val}_topk'] = (
                                topk_metrics.get(f'pass_at_{k_val}', 'N/A')
                                if K >= k_val else 'N/A'
                            )
                            result[f'pass@{k_val}_distinct'] = (
                                distinct_metrics.get(f'pass_at_{k_val}', 'N/A')
                                if K >= k_val else 'N/A'
                            )
                        all_results_by_mode[mode_name].append(result)

                    if logger:
                        strict_topk_metrics = get_metrics_for_mode(utility_topk_results, 'strict')
                        strict_distinct_metrics = get_metrics_for_mode(utility_distinct_results, 'strict')
                        strict_bestofk_topk_metrics = (
                            get_metrics_for_mode(bestofk_results_by_name.get("topk"), 'strict')
                            if bestofk_results_by_name.get("topk") is not None else {}
                        )
                        strict_bestofk_distinct_metrics = (
                            get_metrics_for_mode(bestofk_results_by_name.get("distinct"), 'strict')
                            if bestofk_results_by_name.get("distinct") is not None else {}
                        )
                        permute_topk_metrics = get_metrics_for_mode(utility_topk_results, 'permute')
                        permute_distinct_metrics = get_metrics_for_mode(utility_distinct_results, 'permute')
                        permute_bestofk_topk_metrics = (
                            get_metrics_for_mode(bestofk_results_by_name.get("topk"), 'permute')
                            if bestofk_results_by_name.get("topk") is not None else {}
                        )
                        permute_bestofk_distinct_metrics = (
                            get_metrics_for_mode(bestofk_results_by_name.get("distinct"), 'permute')
                            if bestofk_results_by_name.get("distinct") is not None else {}
                        )

                        strict_greedy = strict_topk_metrics.get('greedy', 'N/A')
                        strict_bestofk_topk = strict_bestofk_topk_metrics.get('greedy', 'N/A')
                        strict_bestofk_distinct = strict_bestofk_distinct_metrics.get('greedy', 'N/A')
                        strict_avg_topk = strict_topk_metrics.get(f'avg_at_{K}', 'N/A')
                        strict_avg_distinct = strict_distinct_metrics.get(f'avg_at_{K}', 'N/A')
                        strict_pass_topk = strict_topk_metrics.get(f'pass_at_{K}', 'N/A')
                        strict_pass_distinct = strict_distinct_metrics.get(f'pass_at_{K}', 'N/A')
                        permute_greedy = permute_topk_metrics.get('greedy', 'N/A')
                        permute_bestofk_topk = permute_bestofk_topk_metrics.get('greedy', 'N/A')
                        permute_bestofk_distinct = permute_bestofk_distinct_metrics.get('greedy', 'N/A')
                        permute_avg_topk = permute_topk_metrics.get(f'avg_at_{K}', 'N/A')
                        permute_avg_distinct = permute_distinct_metrics.get(f'avg_at_{K}', 'N/A')
                        permute_pass_topk = permute_topk_metrics.get(f'pass_at_{K}', 'N/A')
                        permute_pass_distinct = permute_distinct_metrics.get(f'pass_at_{K}', 'N/A')

                        # Correct counts
                        strict_greedy_n = int(strict_greedy * num_q) if isinstance(strict_greedy, float) else 0
                        strict_bestofk_topk_n = int(strict_bestofk_topk * num_q) if isinstance(strict_bestofk_topk, float) else 0
                        strict_bestofk_distinct_n = int(strict_bestofk_distinct * num_q) if isinstance(strict_bestofk_distinct, float) else 0
                        permute_greedy_n = int(permute_greedy * num_q) if isinstance(permute_greedy, float) else 0
                        permute_bestofk_topk_n = int(permute_bestofk_topk * num_q) if isinstance(permute_bestofk_topk, float) else 0
                        permute_bestofk_distinct_n = int(permute_bestofk_distinct * num_q) if isinstance(permute_bestofk_distinct, float) else 0

                        strict_greedy_str = f"{strict_greedy:.4f}" if isinstance(strict_greedy, float) else str(strict_greedy)
                        strict_bestofk_topk_str = f"{strict_bestofk_topk:.4f}" if isinstance(strict_bestofk_topk, float) else str(strict_bestofk_topk)
                        strict_bestofk_distinct_str = f"{strict_bestofk_distinct:.4f}" if isinstance(strict_bestofk_distinct, float) else str(strict_bestofk_distinct)
                        strict_avg_topk_str = f"{strict_avg_topk:.4f}" if isinstance(strict_avg_topk, float) else str(strict_avg_topk)
                        strict_avg_distinct_str = f"{strict_avg_distinct:.4f}" if isinstance(strict_avg_distinct, float) else str(strict_avg_distinct)
                        strict_pass_topk_str = f"{strict_pass_topk:.4f}" if isinstance(strict_pass_topk, float) else str(strict_pass_topk)
                        strict_pass_distinct_str = f"{strict_pass_distinct:.4f}" if isinstance(strict_pass_distinct, float) else str(strict_pass_distinct)
                        permute_greedy_str = f"{permute_greedy:.4f}" if isinstance(permute_greedy, float) else str(permute_greedy)
                        permute_bestofk_topk_str = f"{permute_bestofk_topk:.4f}" if isinstance(permute_bestofk_topk, float) else str(permute_bestofk_topk)
                        permute_bestofk_distinct_str = f"{permute_bestofk_distinct:.4f}" if isinstance(permute_bestofk_distinct, float) else str(permute_bestofk_distinct)
                        permute_avg_topk_str = f"{permute_avg_topk:.4f}" if isinstance(permute_avg_topk, float) else str(permute_avg_topk)
                        permute_avg_distinct_str = f"{permute_avg_distinct:.4f}" if isinstance(permute_avg_distinct, float) else str(permute_avg_distinct)
                        permute_pass_topk_str = f"{permute_pass_topk:.4f}" if isinstance(permute_pass_topk, float) else str(permute_pass_topk)
                        permute_pass_distinct_str = f"{permute_pass_distinct:.4f}" if isinstance(permute_pass_distinct, float) else str(permute_pass_distinct)

                        logger.info(
                            f"  T={t}, M={M}, K={K}: "
                            f"strict(greedy(utility)={strict_greedy_str}({strict_greedy_n}), "
                            f"bestofK_topk={strict_bestofk_topk_str}({strict_bestofk_topk_n}), "
                            f"bestofK_distinct={strict_bestofk_distinct_str}({strict_bestofk_distinct_n}), "
                            f"avg_topk@{K}={strict_avg_topk_str}, avg_distinct@{K}={strict_avg_distinct_str}, "
                            f"pass_topk@{K}={strict_pass_topk_str}, pass_distinct@{K}={strict_pass_distinct_str}) | "
                            f"permute(greedy(utility)={permute_greedy_str}({permute_greedy_n}), "
                            f"bestofK_topk={permute_bestofk_topk_str}({permute_bestofk_topk_n}), "
                            f"bestofK_distinct={permute_bestofk_distinct_str}({permute_bestofk_distinct_n}), "
                            f"avg_topk@{K}={permute_avg_topk_str}, avg_distinct@{K}={permute_avg_distinct_str}, "
                            f"pass_topk@{K}={permute_pass_topk_str}, pass_distinct@{K}={permute_pass_distinct_str})"
                        )

                except Exception as e:
                    for mode_name in ['strict', 'permute']:
                        failed_result = {
                            'T': t, 'M': M, 'K': K,
                            'greedy(utility)': 'N/A',
                            'greedy(bestofK_topk)': 'N/A',
                            'greedy(bestofK_distinct)': 'N/A',
                            'success': False, 'error': str(e),
                        }
                        for k_val in metric_ks:
                            failed_result[f'avg@{k_val}_topk'] = 'N/A'
                            failed_result[f'avg@{k_val}_distinct'] = 'N/A'
                            failed_result[f'pass@{k_val}_topk'] = 'N/A'
                            failed_result[f'pass@{k_val}_distinct'] = 'N/A'
                        all_results_by_mode[mode_name].append(failed_result)
                    if logger:
                        logger.warning(f"  T={t}, M={M}, K={K}: Failed - {e}")

    target_K = max(K_values) if K_values else 16
    t1_K = 16 if 16 in K_values else target_K
    preferred_target_M = 4 if 4 in M_values else M_values[-1]
    preferred_target_T = 3 if T >= 3 else T

    target_config = _resolve_pred_config(
        base_dir=base_dir,
        dataset=dataset,
        M_values=M_values,
        preferred_M=preferred_target_M,
        preferred_T=preferred_target_T,
    )
    t1_config = _resolve_pred_config(
        base_dir=base_dir,
        dataset=dataset,
        M_values=M_values,
        preferred_M=M_values[0],
        preferred_T=1,
    )

    try:
        target_payload = _evaluate_payload(
            target_config,
            db_files=db_files,
            gold_sqls=gold_sqls,
            K=target_K,
            num_workers=num_workers,
            cached_gold_results=cached_gold_results,
            limit=limit,
            greedy_selection=greedy_selection,
        )
        t1_payload = _evaluate_payload(
            t1_config,
            db_files=db_files,
            gold_sqls=gold_sqls,
            K=t1_K,
            num_workers=num_workers,
            cached_gold_results=cached_gold_results,
            limit=limit,
            greedy_selection=greedy_selection,
        )

        filename_source = target_payload or t1_payload
        if filename_source:
            csv_filename = "problems.csv"
            csv_outputs = [
                os.path.join(filename_source["exp_dir"], csv_filename),
                os.path.join(base_dir, csv_filename),
            ]
            if problem_csv_dir:
                csv_outputs.append(os.path.join(problem_csv_dir, csv_filename))
            _write_requested_problem_csv(
                csv_outputs,
                dataset=dataset,
                base_dir=base_dir,
                M_values=M_values,
                target_payload=target_payload,
                t1_payload=t1_payload,
                gold_sqls=gold_sqls,
                cached_gold_results=cached_gold_results,
                logger=logger,
            )
    except Exception as exc:
        if logger:
            logger.warning(f"  Per-problem CSV failed: {exc}")

    for mode_name, mode_results in all_results_by_mode.items():
        mode_results.sort(key=lambda x: (x['M'], x['T'], x['K']))

        if mode_results:
            csv_fields = [
                'M', 'T', 'K',
                'greedy(utility)',
                'greedy(bestofK_topk)',
                'greedy(bestofK_distinct)',
            ]
            for k_val in metric_ks:
                csv_fields.append(f'avg@{k_val}_topk')
                csv_fields.append(f'avg@{k_val}_distinct')
            for k_val in metric_ks:
                csv_fields.append(f'maj@{k_val}_topk')
                csv_fields.append(f'maj@{k_val}_distinct')
            for k_val in metric_ks:
                csv_fields.append(f'pass@{k_val}_topk')
                csv_fields.append(f'pass@{k_val}_distinct')
            csv_rows = [{k: r.get(k, 'N/A') for k in csv_fields} for r in mode_results]

            with open(results_csv_map[mode_name], 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=csv_fields)
                writer.writeheader()
                writer.writerows(csv_rows)

            if logger:
                logger.info(f"{mode_name} results saved to: {results_csv_map[mode_name]}")

            print_grid_search_results(
                mode_results,
                metric_ks,
                title=(
                    "Grid Search Results - Strict (Column Order Sensitive)"
                    if mode_name == 'strict'
                    else "Grid Search Results - Permute (Column Permutation Allowed)"
                ),
            )

    return all_results_by_mode


def print_grid_search_results(
    results: List[Dict[str, Any]],
    metric_ks: Optional[List[int]] = None,
    title: str = "Grid Search Results",
):
    """Print formatted grid search results table."""
    if metric_ks is None:
        metric_ks = [16, 8, 4]

    headers = [
        'M', 'T', 'K',
        'greedy(utility)',
        'bestofK_topk',
        'bestofK_distinct',
    ]
    for k in metric_ks:
        headers.extend([f'avg@{k}_topk', f'avg@{k}_distinct'])
    for k in metric_ks:
        headers.extend([f'pass@{k}_topk', f'pass@{k}_distinct'])

    table_width = max(120, len(headers) * 16)
    print("\n" + "=" * table_width)
    print(title)
    print("=" * table_width)
    print(" ".join(f"{header:<16}" for header in headers))
    print("-" * table_width)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v) if v != 'N/A' else '-'

    for row in results:
        values = [
            f"{row['M']:<10}",
            f"{row['T']:<10}",
            f"{row['K']:<10}",
            f"{fmt(row.get('greedy(utility)', row.get('greedy', 'N/A'))):<16}",
            f"{fmt(row.get('greedy(bestofK_topk)', row.get('greedy(bestofK)', 'N/A'))):<16}",
            f"{fmt(row.get('greedy(bestofK_distinct)', 'N/A')):<16}",
        ]
        for k in metric_ks:
            values.extend([
                f"{fmt(row.get(f'avg@{k}_topk', row.get(f'avg@{k}', 'N/A'))):<16}",
                f"{fmt(row.get(f'avg@{k}_distinct', 'N/A')):<16}",
            ])
        for k in metric_ks:
            values.extend([
                f"{fmt(row.get(f'pass@{k}_topk', row.get(f'pass@{k}', 'N/A'))):<16}",
                f"{fmt(row.get(f'pass@{k}_distinct', 'N/A')):<16}",
            ])
        print(" ".join(values))

    print("=" * table_width)
