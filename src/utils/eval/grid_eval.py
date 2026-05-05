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
    initial_problems=None, start_iter_override=None,
):
    """Run evolution loop on a (possibly chunked) subset of data for a single M value."""
    evolve.m_suffix = m_suffix

    problems = initial_problems if initial_problems is not None else Pool.initialize_problems(data)
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_iter = 0 if start_iter_override is None else start_iter_override
    if args.resume and start_iter_override is None and initial_problems is None:
        loaded, last_iter = Pool.load_latest(checkpoint_dir)
        if loaded is not None:
            problems = loaded
            start_iter = last_iter + 1
            logger.info(f"Resuming from iteration {start_iter}")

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
            log_dir = os.path.join('logs', 'multi_turn', evolve.limit_prefix, evolve.method_tag, evolve.dataset, evolve.model_tag)
        log_suffix = getattr(evolve, 'log_suffix', '')
        if log_suffix:
            log_dir = os.path.join(log_dir, log_suffix)

        candidate_dir = os.path.join(log_dir, 'candidate')
        jsonl_file = os.path.join(candidate_dir, f'{evolve.model_tag}{m_suffix}_candidates.jsonl')
        Pool.save_all_to_jsonl(problems, jsonl_file)
        logger.info(f"Saved candidates to: {jsonl_file}")

    return output_dir


def _clone_problems(problems):
    """Deep-copy a problem list via pickle to isolate state across M runs."""
    return pickle.loads(pickle.dumps(problems))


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
    chunk_size = getattr(args, 'chunk_size', None)
    share_round0 = (
        not args.eval_only
        and not args.resume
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
            output_dir = args.output if len(M_values) == 1 else os.path.join(args.output, f'M{M}')
            m_suffix = f'_M{M}' if len(M_values) > 1 else ''

            if chunk_size and len(dataset) > chunk_size:
                num_chunks = (len(dataset) + chunk_size - 1) // chunk_size
                logger.subsection(f"M={M} Chunked ({num_chunks} chunks × {chunk_size})")
                logger.info(f"Output: {output_dir}")

                chunk_results = []
                for ci in range(num_chunks):
                    start = ci * chunk_size
                    end = min(start + chunk_size, len(dataset))
                    chunk = dataset[start:end]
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
                        )
                    else:
                        result_file = _run_evolve_on_data(
                            args, evolve, chunk, M, chunk_dir, m_suffix,
                            time_logger, logger, print_config=(ci == 0),
                        )
                    chunk_results.append(result_file)
                    logger.info(f"── Chunk {ci+1}/{num_chunks} done")

                # Merge checkpoints for all iterations
                checkpoint_dir = os.path.join(output_dir, 'checkpoints')
                os.makedirs(checkpoint_dir, exist_ok=True)
                for t in range(args.T):
                    merged_problems = []
                    all_found = True
                    for ci in range(num_chunks):
                        chunk_ckpt = os.path.join(output_dir, f'chunk_{ci}', 'checkpoints', f'problems_iter_{t}.pkl')
                        if os.path.exists(chunk_ckpt):
                            with open(chunk_ckpt, 'rb') as fh:
                                merged_problems.extend(pickle.load(fh))
                        else:
                            all_found = False
                            break
                    if all_found and merged_problems:
                        merged_ckpt = os.path.join(checkpoint_dir, f'problems_iter_{t}.pkl')
                        with open(merged_ckpt, 'wb') as fh:
                            pickle.dump(merged_problems, fh)
                        logger.info(f"  Merged checkpoint iter_{t}: {len(merged_problems)} problems")

                        # Extract results for this iteration
                        result_file = os.path.join(output_dir, f'{args.dataset}_T{t+1}_results.json')
                        extract_checkpoint(merged_ckpt, result_file, max_candidates=args.K)
                        logger.info(f"  Extracted T{t+1} results: {result_file}")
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
        checkpoint_file = os.path.join(args.output, 'checkpoints', 'problems_iter_0.pkl')
        pred_file = resolve_single_turn_pred_file(args.output, args.dataset)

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
            extract_checkpoint(checkpoint_file, pred_file, max_candidates=args.K)
            logger.info(f"Extracted single-turn results to: {pred_file}")

        with time_logger.time('evaluation'):
            if args.dataset == 'bird':
                from utils.eval.evaluation_bird import run_eval
                run_eval(
                    gold_file=os.path.join(args.data_dir, 'dev.json'),
                    pred_file=pred_file,
                    db_path=args.database_path or os.path.join(args.data_dir, 'database'),
                    mode='all_metrics',
                    save_dir=args.output,
                    sampling_num=args.K,
                    limit=args.limit,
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
                    save_dir=args.output,
                    sampling_num=args.K,
                    limit=args.limit,
                )
    else:
        eval_K_values = build_eval_k_values(args.K)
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
        )

    logger.section("COMPLETED")


def extract_checkpoint(checkpoint_file: str, output_file: str, max_candidates: int = 16):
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
        db_id = pool.problem_meta.get('db_id', problem.db_id)
        question = pool.problem_meta.get('question', problem.question)
        gold_sql = pool.problem_meta.get('gold_sql', problem.gold_sql)

        # Extract top-K candidates from pool
        candidates = []
        if hasattr(pool, 'get_top_k'):
            current_iter = getattr(pool, 'current_iter', None)
            try:
                candidates = pool.get_top_k(max_candidates, t=current_iter)
            except:
                candidates = []

        if not candidates and hasattr(pool, 'candidates'):
            candidates = list(pool.candidates[:max_candidates])

        # Extract SQL and exec_info
        extracted_sqls = []
        exec_infos = []
        for cand in candidates:
            sql = cand.sql or extract_sql_from_response(cand.raw_response or '')
            extracted_sqls.append(sql)
            exec_infos.append(cand.exec_info or {})

        query = next((sql for sql in extracted_sqls if sql), "")

        results.append({
            'db_id': db_id,
            'question': question,
            'query': query,
            'pred_sqls': extracted_sqls,
            'exec_infos': exec_infos,
            'gold_sql': gold_sql,
        })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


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


def _load_pred_data(pred_file: str, limit: Optional[int]):
    """Load prediction data from JSON file."""
    with open(pred_file) as f:
        pred_results = json.load(f)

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
        exec_infos_list = raw_exec_infos_list
        has_valid_cache = any(
            infos and any(info.get('result') is not None for info in infos)
            for infos in exec_infos_list
        )
        if not has_valid_cache:
            exec_infos_list = None

    questions = [res.get("question", "") for res in pred_results]
    return pred_sqls_list, exec_infos_list, raw_exec_infos_list, questions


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


def _exp_dir_for_m(base_dir: str, M_values: List[int], M: int) -> str:
    return base_dir if len(M_values) == 1 else os.path.join(base_dir, f"M{M}")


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
) -> Optional[Dict[str, Any]]:
    if not config:
        return None

    pred_sqls_list, exec_infos_list, raw_exec_infos_list, questions = _load_pred_data(
        config["pred_file"],
        limit,
    )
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

    field_map = [
        ("problem_idx", "problem_idx"),
        ("problem", "problem"),
        ("gt", "gt"),
        ("t3_m4_kmax_greedy_correct", "greedy_correct"),
        ("t3_m4_kmax_greedy_pred", "greedy_pred"),
        ("t1_maj16_correct", "t1_maj_correct"),
        ("t1_maj16_pred", "t1_maj_pred"),
        ("t1_greedy_correct", "t1_greedy_correct"),
        ("t1_greedy_pred", "t1_greedy_pred"),
        ("input_tokens", "input_tokens"),
        ("output_tokens", "output_tokens"),
        ("t1_input_tokens", "t1_input_tokens"),
        ("t1_output_tokens", "t1_output_tokens"),
    ]

    with open(source_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [
            {dst: row.get(src, "") for src, dst in field_map}
            for row in reader
        ]

    deduped_files = []
    for output_file in output_files:
        if output_file and output_file not in deduped_files:
            deduped_files.append(output_file)

    fields = [dst for _src, dst in field_map]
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
        exp_dir = base_dir if len(M_values) == 1 else os.path.join(base_dir, f'M{M}')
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
                extract_checkpoint(checkpoint_file, output_file, max_candidates=max_K)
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

    for M in M_values:
        exp_dir = base_dir if len(M_values) == 1 else os.path.join(base_dir, f'M{M}')

        for t in range(1, T + 1):
            pred_file = os.path.join(exp_dir, f'{dataset}_T{t}_results.json')

            if not os.path.exists(pred_file):
                continue

            pred_sqls_list, exec_infos_list, _raw_exec_infos_list, questions = _load_pred_data(pred_file, limit)

            for K in K_values:
                try:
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

                    num_q = results.get('num_questions', len(questions))

                    for mode_name in ['strict', 'permute']:
                        mode_metrics = get_metrics_for_mode(results, mode_name)
                        result = {
                            'T': t, 'M': M, 'K': K,
                            'greedy': mode_metrics.get('greedy', 'N/A'),
                            'success': True,
                        }
                        for k_val in metric_ks:
                            result[f'maj@{k_val}'] = (
                                mode_metrics.get(f'major_voting_{k_val}', 'N/A')
                                if K >= k_val else 'N/A'
                            )
                            result[f'pass@{k_val}'] = (
                                mode_metrics.get(f'pass_at_{k_val}', 'N/A')
                                if K >= k_val else 'N/A'
                            )
                        all_results_by_mode[mode_name].append(result)

                    if logger:
                        strict_metrics = get_metrics_for_mode(results, 'strict')
                        permute_metrics = get_metrics_for_mode(results, 'permute')
                        strict_greedy = strict_metrics.get('greedy', 'N/A')
                        strict_pass_k = strict_metrics.get(f'pass_at_{K}', 'N/A')
                        permute_greedy = permute_metrics.get('greedy', 'N/A')
                        permute_pass_k = permute_metrics.get(f'pass_at_{K}', 'N/A')

                        # Correct counts
                        strict_greedy_n = int(strict_greedy * num_q) if isinstance(strict_greedy, float) else 0
                        permute_greedy_n = int(permute_greedy * num_q) if isinstance(permute_greedy, float) else 0
                        strict_pass_n = int(strict_pass_k * num_q) if isinstance(strict_pass_k, float) else 0
                        permute_pass_n = int(permute_pass_k * num_q) if isinstance(permute_pass_k, float) else 0

                        # maj@K correct count
                        strict_maj_key = f'major_voting_{K}'
                        permute_maj_key = f'major_voting_{K}'
                        strict_maj = strict_metrics.get(strict_maj_key, 'N/A')
                        permute_maj = permute_metrics.get(permute_maj_key, 'N/A')
                        strict_maj_n = int(strict_maj * num_q) if isinstance(strict_maj, float) else 0
                        permute_maj_n = int(permute_maj * num_q) if isinstance(permute_maj, float) else 0

                        strict_greedy_str = f"{strict_greedy:.4f}" if isinstance(strict_greedy, float) else str(strict_greedy)
                        strict_pass_str = f"{strict_pass_k:.4f}" if isinstance(strict_pass_k, float) else str(strict_pass_k)
                        strict_maj_str = f"{strict_maj:.4f}" if isinstance(strict_maj, float) else str(strict_maj)
                        permute_greedy_str = f"{permute_greedy:.4f}" if isinstance(permute_greedy, float) else str(permute_greedy)
                        permute_pass_str = f"{permute_pass_k:.4f}" if isinstance(permute_pass_k, float) else str(permute_pass_k)
                        permute_maj_str = f"{permute_maj:.4f}" if isinstance(permute_maj, float) else str(permute_maj)

                        logger.info(
                            f"  T={t}, M={M}, K={K}: "
                            f"strict(greedy={strict_greedy_str}({strict_greedy_n}), maj@{K}={strict_maj_str}({strict_maj_n}), pass@{K}={strict_pass_str}({strict_pass_n})) | "
                            f"permute(greedy={permute_greedy_str}({permute_greedy_n}), maj@{K}={permute_maj_str}({permute_maj_n}), pass@{K}={permute_pass_str}({permute_pass_n}))"
                        )

                except Exception as e:
                    for mode_name in ['strict', 'permute']:
                        failed_result = {
                            'T': t, 'M': M, 'K': K,
                            'greedy': 'N/A',
                            'success': False, 'error': str(e),
                        }
                        for k_val in metric_ks:
                            failed_result[f'maj@{k_val}'] = 'N/A'
                            failed_result[f'pass@{k_val}'] = 'N/A'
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
        )
        t1_payload = _evaluate_payload(
            t1_config,
            db_files=db_files,
            gold_sqls=gold_sqls,
            K=t1_K,
            num_workers=num_workers,
            cached_gold_results=cached_gold_results,
            limit=limit,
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
            csv_fields = ['M', 'T', 'K', 'greedy']
            for k_val in metric_ks:
                csv_fields.append(f'maj@{k_val}')
            for k_val in metric_ks:
                csv_fields.append(f'pass@{k_val}')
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

    headers = ['M', 'T', 'K', 'greedy']
    headers.extend([f'maj@{k}' for k in metric_ks])
    headers.extend([f'pass@{k}' for k in metric_ks])

    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)
    print(" ".join(f"{header:<10}" for header in headers))
    print("-" * 120)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v) if v != 'N/A' else '-'

    for row in results:
        values = [
            f"{row['M']:<10}",
            f"{row['T']:<10}",
            f"{row['K']:<10}",
            f"{fmt(row['greedy']):<10}",
        ]
        values.extend(f"{fmt(row.get(f'maj@{k}', 'N/A')):<10}" for k in metric_ks)
        values.extend(f"{fmt(row.get(f'pass@{k}', 'N/A')):<10}" for k in metric_ks)
        print(" ".join(values))

    print("=" * 120)
