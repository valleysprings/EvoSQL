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
    DEFAULT_NUM_WORKERS,
    DEFAULT_TIMEOUT,
)
from memory.pool import Pool


def _run_evolve_on_data(
    args, evolve, data, M, output_dir, m_suffix,
    time_logger, logger, print_config=True,
):
    """Run evolution loop on a (possibly chunked) subset of data for a single M value."""
    evolve.m_suffix = m_suffix

    problems = Pool.initialize_problems(data)
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_iter = 0
    if args.resume:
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

        candidate_dir = os.path.join(log_dir, 'candidate')
        jsonl_file = os.path.join(candidate_dir, f'{evolve.model_tag}{m_suffix}_candidates.jsonl')
        Pool.save_all_to_jsonl(problems, jsonl_file)
        logger.info(f"Saved candidates to: {jsonl_file}")

    return output_dir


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

    if not args.eval_only:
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
        pred_file = os.path.join(args.output, f'{args.dataset}_self_evolve_results.json')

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
        eval_K_values = [int(k.strip()) for k in args.eval_K_values.split(',')]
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
    K_values: List[int] = [4, 8, 16],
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

    results_csv = os.path.join(base_dir, 'grid_search_results.csv')
    all_results = []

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

                    result = {
                        'T': t, 'M': M, 'K': K,
                        'greedy': results.get('greedy', 'N/A'),
                        'maj@4': results.get('major_voting_4', 'N/A') if K >= 4 else 'N/A',
                        'maj@8': results.get('major_voting_8', 'N/A') if K >= 8 else 'N/A',
                        'maj@16': results.get('major_voting_16', 'N/A') if K >= 16 else 'N/A',
                        'pass@4': results.get('pass_at_4', 'N/A') if K >= 4 else 'N/A',
                        'pass@8': results.get('pass_at_8', 'N/A') if K >= 8 else 'N/A',
                        'pass@16': results.get('pass_at_16', 'N/A') if K >= 16 else 'N/A',
                        'success': True,
                    }
                    all_results.append(result)

                    if logger:
                        greedy = results['greedy']
                        pass_k = results.get(f'pass_at_{K}', 'N/A')
                        greedy_str = f"{greedy:.4f}" if isinstance(greedy, float) else str(greedy)
                        pass_k_str = f"{pass_k:.4f}" if isinstance(pass_k, float) else str(pass_k)
                        logger.info(f"  T={t}, M={M}, K={K}: greedy={greedy_str}, pass@{K}={pass_k_str}")

                except Exception as e:
                    all_results.append({
                        'T': t, 'M': M, 'K': K,
                        'greedy': 'N/A', 'maj@4': 'N/A', 'maj@8': 'N/A', 'maj@16': 'N/A',
                        'pass@4': 'N/A', 'pass@8': 'N/A', 'pass@16': 'N/A',
                        'success': False, 'error': str(e),
                    })
                    if logger:
                        logger.warning(f"  T={t}, M={M}, K={K}: Failed - {e}")

    # Sort and save results
    all_results.sort(key=lambda x: (x['M'], x['T'], x['K']))

    if all_results:
        csv_fields = ['M', 'T', 'K', 'greedy', 'maj@4', 'maj@8', 'maj@16', 'pass@4', 'pass@8', 'pass@16']
        csv_rows = [{k: r.get(k, 'N/A') for k in csv_fields} for r in all_results]

        with open(results_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            writer.writerows(csv_rows)

        if logger:
            logger.info(f"Results saved to: {results_csv}")

        print_grid_search_results(all_results)

    return all_results


def print_grid_search_results(results: List[Dict[str, Any]]):
    """Print formatted grid search results table."""
    print("\n" + "=" * 120)
    print("Grid Search Results")
    print("=" * 120)
    print(f"{'M':<4} {'T':<4} {'K':<6} {'greedy':<10} {'maj@4':<10} {'maj@8':<10} {'maj@16':<10} {'pass@4':<10} {'pass@8':<10} {'pass@16':<10}")
    print("-" * 120)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v) if v != 'N/A' else '-'

    for row in results:
        print(f"{row['M']:<4} {row['T']:<4} {row['K']:<6} {fmt(row['greedy']):<10} {fmt(row['maj@4']):<10} {fmt(row['maj@8']):<10} {fmt(row['maj@16']):<10} {fmt(row['pass@4']):<10} {fmt(row['pass@8']):<10} {fmt(row['pass@16']):<10}")

    print("=" * 120)
