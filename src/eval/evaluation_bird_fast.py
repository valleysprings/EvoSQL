"""
Fast BIRD Evaluation using pre-computed execution results.

This script reuses exec_info (result, has_result, syntax_valid) from
the self-evolve stage to avoid re-executing pred SQLs.

Only gold SQLs need to be executed once per problem.
"""

import json
import argparse
import os
import random
import sqlite3
from func_timeout import func_timeout, FunctionTimedOut
import multiprocessing as mp

random.seed(42)

# Global for multiprocessing callback
gold_results = None


def execute_gold_sql(data_idx, db_file, sql, timeout=30):
    """Execute gold SQL and return sorted result for direct comparison."""
    try:
        def _execute():
            conn = sqlite3.connect(db_file)
            cursor = conn.cursor()
            try:
                cursor.execute(sql)
                rows = cursor.fetchall()
                return rows
            finally:
                conn.close()

        rows = func_timeout(timeout, _execute)
        # Use same format as self-evolve: sorted list of lists
        # Use sort key that handles None values (Python 3 can't compare None with other types)
        def sort_key(row):
            return tuple((0, v) if v is not None else (1, '') for v in row)
        sorted_rows = sorted([list(row) for row in rows], key=sort_key) if rows else []
        has_result = len(rows) > 0
        return data_idx, sorted_rows, has_result, True
    except FunctionTimedOut:
        return data_idx, None, False, False
    except Exception as e:
        return data_idx, None, False, False


def execute_gold_callback(result):
    data_idx, exec_result, has_result, valid = result
    gold_results.append({
        'data_idx': data_idx,
        'result': exec_result,
        'has_result': has_result,
        'valid': valid
    })


def compute_gold_results(db_files, gold_sqls, num_cpus=32, timeout=30):
    """Execute gold SQLs in parallel and get execution results."""
    global gold_results
    gold_results = []

    pool = mp.Pool(processes=num_cpus)
    for idx, (db_file, sql) in enumerate(zip(db_files, gold_sqls)):
        pool.apply_async(
            execute_gold_sql,
            args=(idx, db_file, sql, timeout),
            callback=execute_gold_callback
        )
    pool.close()
    pool.join()

    # Sort by index
    gold_results = sorted(gold_results, key=lambda x: x['data_idx'])
    return gold_results


def results_match(pred_result, gold_result):
    """Compare two execution results directly."""
    if pred_result is None or gold_result is None:
        return False
    # Direct comparison of sorted results
    return pred_result == gold_result


def major_voting_fast(exec_infos_list, pred_sqls_list, sampling_num):
    """
    Fast major voting using pre-computed execution results.
    No SQL execution needed!
    """
    mj_results = []

    for exec_infos, pred_sqls in zip(exec_infos_list, pred_sqls_list):
        exec_infos = exec_infos[:sampling_num]
        sqls = pred_sqls[:sampling_num]

        voting = {}
        for exec_info, sql in zip(exec_infos, sqls):
            is_valid = exec_info.get('syntax_valid', False) and exec_info.get('has_result', False)
            if not is_valid:
                continue

            result = exec_info.get('result')
            if result is not None:
                result_key = str(result)
                if result_key not in voting:
                    voting[result_key] = {'votes': 0, 'sql': sql, 'exec_info': exec_info}
                voting[result_key]['votes'] += 1

        if voting:
            best = max(voting.values(), key=lambda x: x['votes'])
            mj_results.append((best['sql'], best['exec_info']))
        elif sqls:
            mj_results.append((sqls[0], exec_infos[0] if exec_infos else {}))
        else:
            mj_results.append(("Error SQL", {}))

    return mj_results


def compute_pass_at_k_fast(exec_infos_list, gold_results_list, sampling_num):
    """Fast pass@K computation using pre-computed execution results."""
    correct = 0
    total = len(exec_infos_list)

    for exec_infos, gold_info in zip(exec_infos_list, gold_results_list):
        gold_result = gold_info['result']
        gold_valid = gold_info['valid']
        gold_has_result = gold_info['has_result']

        exec_infos = exec_infos[:sampling_num]

        found_match = False
        for exec_info in exec_infos:
            is_valid = exec_info.get('syntax_valid', False) and exec_info.get('has_result', False)
            pred_result = exec_info.get('result')
            pred_has_result = exec_info.get('has_result', False)

            if gold_valid and is_valid and results_match(pred_result, gold_result):
                found_match = True
                break
            if not gold_has_result and not pred_has_result and exec_info.get('syntax_valid', False):
                found_match = True
                break

        if found_match:
            correct += 1

    return correct / total if total > 0 else 0.0


def evaluate_fast(pred_file, gold_file, db_path, mode='all_metrics',
                  sampling_num=16, num_cpus=32, timeout=30):
    """
    Fast BIRD evaluation using pre-computed execution results.
    """
    # Load predictions
    with open(pred_file, 'r') as f:
        predictions = json.load(f)

    # Load gold data (BIRD format: JSON with db_id, SQL fields)
    with open(gold_file, 'r') as f:
        gold_data = json.load(f)

    # Prepare data
    db_files = []
    gold_sqls = []
    pred_sqls_list = []
    exec_infos_list = []

    for pred, gold in zip(predictions, gold_data):
        db_id = pred['db_id']
        db_file = os.path.join(db_path, db_id, f"{db_id}.sqlite")
        db_files.append(db_file)
        gold_sqls.append(gold.get('SQL', ''))
        pred_sqls_list.append(pred.get('pred_sqls', [pred.get('query', '')]))
        exec_infos_list.append(pred.get('exec_infos', []))

    print(f"Loaded {len(predictions)} predictions")
    print(f"Loaded {len(gold_data)} gold SQLs")

    # Check actual sample counts
    min_samples = min(len(e) for e in exec_infos_list) if exec_infos_list else 0
    max_samples = max(len(e) for e in exec_infos_list) if exec_infos_list else 0
    print(f"Sample counts: min={min_samples}, max={max_samples}, requested K={sampling_num}")

    # Note: We now always compute metrics for all k values.
    # Each problem uses min(k, len(its_candidates)) candidates.
    # This ensures we get results even when some problems have fewer candidates.

    # Check if exec_infos field exists (allow empty lists and None results)
    has_exec_infos = all('exec_infos' in pred for pred in predictions)
    if not has_exec_infos:
        print("WARNING: exec_infos field not available in predictions")
        print("This may be data from before the optimization. Consider re-running extraction.")
        return {}

    # Execute gold SQLs once
    print(f"\nExecuting gold SQLs ({len(gold_sqls)} queries)...")
    gold_results_list = compute_gold_results(db_files, gold_sqls, num_cpus=num_cpus, timeout=timeout)
    print(f"Done! Valid gold results: {sum(1 for g in gold_results_list if g['valid'])}/{len(gold_results_list)}")

    results = {}

    # Greedy search
    greedy_correct = 0
    for exec_infos, gold_info in zip(exec_infos_list, gold_results_list):
        if exec_infos:
            pred_result = exec_infos[0].get('result')
            is_valid = exec_infos[0].get('syntax_valid', False) and exec_infos[0].get('has_result', False)

            if gold_info['valid'] and is_valid and results_match(pred_result, gold_info['result']):
                greedy_correct += 1
            elif not gold_info['has_result'] and not exec_infos[0].get('has_result', False) and exec_infos[0].get('syntax_valid', False):
                greedy_correct += 1

    greedy_acc = greedy_correct / len(predictions)
    results['greedy'] = greedy_acc
    print(f"\nGreedy Search: {greedy_acc:.4f}")

    # Major voting - always compute, each problem uses min(k, len(candidates))
    for k in [4, 8, 16]:
        if k <= sampling_num:
            mj_results = major_voting_fast(exec_infos_list, pred_sqls_list, k)
            mj_correct = 0
            for (mj_sql, mj_exec_info), gold_info in zip(mj_results, gold_results_list):
                pred_result = mj_exec_info.get('result')
                is_valid = mj_exec_info.get('syntax_valid', False) and mj_exec_info.get('has_result', False)

                if gold_info['valid'] and is_valid and results_match(pred_result, gold_info['result']):
                    mj_correct += 1
                elif not gold_info['has_result'] and not mj_exec_info.get('has_result', False) and mj_exec_info.get('syntax_valid', False):
                    mj_correct += 1

            mj_acc = mj_correct / len(predictions)
            results[f'maj@{k}'] = mj_acc
            print(f"Major Voting (k={k:2d}): {mj_acc:.4f}")

    # Pass@K - always compute, each problem uses min(k, len(candidates))
    for k in [1, 4, 8, 16]:
        if k <= sampling_num:
            pass_acc = compute_pass_at_k_fast(exec_infos_list, gold_results_list, k)
            results[f'pass@{k}'] = pass_acc
            print(f"Pass@{k:2d} Accuracy: {pass_acc:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Fast BIRD Evaluation')
    parser.add_argument('--pred', type=str, required=True, help='Path to prediction file')
    parser.add_argument('--gold', type=str, required=True, help='Path to gold JSON file')
    parser.add_argument('--db_path', type=str, required=True, help='Path to database directory')
    parser.add_argument('--mode', type=str, default='all_metrics', help='Evaluation mode')
    parser.add_argument('--sampling_num', type=int, default=16, help='Number of samples')
    parser.add_argument('--num_cpus', type=int, default=32, help='Number of parallel workers')
    parser.add_argument('--timeout', type=int, default=30, help='Execution timeout')
    parser.add_argument('--save_dir', type=str, default=None, help='Directory to save results')

    args = parser.parse_args()

    results = evaluate_fast(
        pred_file=args.pred,
        gold_file=args.gold,
        db_path=args.db_path,
        mode=args.mode,
        sampling_num=args.sampling_num,
        num_cpus=args.num_cpus,
        timeout=args.timeout
    )


if __name__ == '__main__':
    main()
