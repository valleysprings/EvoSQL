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


def extract_checkpoint(checkpoint_file: str, output_file: str, original_file: str, max_candidates: int = 16):
    """
    Extract candidates from checkpoint to JSON (for new lineage/iteration format).

    Args:
        checkpoint_file: Path to checkpoint pickle file
        output_file: Path to output JSON file
        original_file: Path to original dataset JSON file
        max_candidates: Maximum number of candidates to extract (should be max(K_values))
    """
    with open(checkpoint_file, 'rb') as f:
        problems = pickle.load(f)

    with open(original_file, 'r') as f:
        original = json.load(f)

    # Sanity check: checkpoint and original should have same number of problems
    assert len(problems) <= len(original), (
        f"Checkpoint has {len(problems)} problems but original file has {len(original)}. "
        f"Checkpoint: {checkpoint_file}, Original: {original_file}"
    )

    results = []
    for prob_idx, problem in enumerate(problems):
        # Get metadata from original file
        orig = original[prob_idx]

        # Always extract from pool (has ALL candidates with scores).
        # selected_candidates only has M entries at the final iteration,
        # which would cripple pass@K for K > M.
        candidates = []
        pool = problem.pool
        if pool is not None:
            if hasattr(pool, 'get_top_k'):
                current_iter = getattr(pool, 'current_iter', None)
                try:
                    candidates = pool.get_top_k(max_candidates, t=current_iter)
                except TypeError:
                    candidates = pool.get_top_k(max_candidates)
                except Exception:
                    candidates = []

            if not candidates and hasattr(pool, 'get_top_candidates'):
                try:
                    candidates = pool.get_top_candidates(max_candidates)
                except Exception:
                    candidates = []

            if not candidates and hasattr(pool, 'candidates'):
                candidates = list(pool.candidates[:max_candidates])

        # Fallback: top_k_candidates > selected_candidates > direct candidates
        if not candidates:
            top_k_candidates = problem.top_k_candidates or []
            if top_k_candidates:
                candidates = top_k_candidates[:max_candidates]
            elif problem.selected_candidates:
                candidates = problem.selected_candidates[:max_candidates]
            else:
                candidates = (problem.candidates or [])[:max_candidates]

        # Extract SQL and exec_info
        extracted_sqls = []
        exec_infos = []
        for cand in candidates:
            text = cand.raw_response or cand.sql
            exec_info = cand.exec_info
            sql = extract_sql_from_response(text)
            extracted_sqls.append(sql)
            exec_infos.append(exec_info)

        query = next((sql for sql in extracted_sqls if sql), "")

        results.append({
            'db_id': orig.get('db_id', problem.db_id),
            'question': orig.get('question', problem.question),
            'query': query,
            'pred_sqls': extracted_sqls,
            'exec_infos': exec_infos,
            'gold_sql': orig.get('SQL', orig.get('gold_sql', ''))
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
        original_file = os.path.join(exp_dir, f'{dataset}_self_evolve_results.json')
        checkpoint_dir = os.path.join(exp_dir, 'checkpoints')

        if not os.path.exists(original_file):
            if logger:
                logger.warning(f"M={M}: Original file not found: {original_file}")
            continue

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
                    checkpoint_file = os.path.join(checkpoint_dir, f'iter_{last_available_iter}.pkl')
                    if logger:
                        logger.info(f"  M={M}, T={t+1}: Using iter_{last_available_iter}.pkl (early stopped)")
                else:
                    continue

            try:
                extract_checkpoint(checkpoint_file, output_file, original_file, max_candidates=max_K)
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
