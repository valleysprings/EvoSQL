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
from typing import List, Dict, Any, Optional

from utils.parser.llm import extract_sql_from_response
from utils.eval.sql_execution import (
    run_all_metrics,
    execute_sqls_parallel,
    print_all_metrics,
    get_metrics_for_mode,
    DEFAULT_NUM_WORKERS,
    DEFAULT_TIMEOUT,
)
from memory.pool import Pool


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

        if not os.path.exists(pred_file):
            if not os.path.exists(checkpoint_file):
                raise FileNotFoundError(
                    f"Missing single-turn checkpoint: {checkpoint_file}"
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

    # Extract cached exec_infos if available
    exec_infos_list = None
    if pred_results and "exec_infos" in pred_results[0]:
        exec_infos_list = [res.get("exec_infos", []) for res in pred_results]
        has_valid_cache = any(
            infos and any(info.get('result') is not None for info in infos)
            for infos in exec_infos_list
        )
        if not has_valid_cache:
            exec_infos_list = None

    return pred_sqls_list, exec_infos_list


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

    # Phase 1: Load gold data and execute gold SQLs ONCE
    if logger:
        logger.info("Phase 1: Loading gold data and executing gold SQLs...")

    db_files, gold_sqls, gold_file, db_path = _load_gold_data(
        dataset, data_dir, database_path, limit
    )

    if logger:
        logger.info(f"  Loaded {len(gold_sqls)} gold samples")

    cached_gold_results = execute_sqls_parallel(db_files, gold_sqls, num_workers, DEFAULT_TIMEOUT)

    if logger:
        valid_count = sum(1 for r in cached_gold_results if r.get('valid'))
        logger.info(f"  Executed gold SQLs: {valid_count}/{len(gold_sqls)} valid")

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

            pred_sqls_list, exec_infos_list = _load_pred_data(pred_file, limit)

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
                        strict_greedy_str = f"{strict_greedy:.4f}" if isinstance(strict_greedy, float) else str(strict_greedy)
                        strict_pass_k_str = f"{strict_pass_k:.4f}" if isinstance(strict_pass_k, float) else str(strict_pass_k)
                        permute_greedy_str = f"{permute_greedy:.4f}" if isinstance(permute_greedy, float) else str(permute_greedy)
                        permute_pass_k_str = f"{permute_pass_k:.4f}" if isinstance(permute_pass_k, float) else str(permute_pass_k)
                        logger.info(
                            f"  T={t}, M={M}, K={K}: "
                            f"strict(greedy={strict_greedy_str}, pass@{K}={strict_pass_k_str}) | "
                            f"permute(greedy={permute_greedy_str}, pass@{K}={permute_pass_k_str})"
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
