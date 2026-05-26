"""
Spider Dataset Evaluation.

Uses unified sql_execution.run_all_metrics() for all evaluation logic.
This file only handles Spider-specific data loading and result saving.
"""
import sys
import json
import argparse
import os
import re

from utils.eval.sql_execution import (
    run_all_metrics,
    print_all_metrics,
    get_metrics_for_mode,
    save_partial_pass_details,
    DEFAULT_NUM_WORKERS,
    DEFAULT_TIMEOUT,
)


def parse_option():
    parser = argparse.ArgumentParser(description='Spider Dataset Evaluation')
    parser.add_argument('--pred', type=str, required=True, help='Prediction file path')
    parser.add_argument('--gold', type=str, required=True, help='Gold file path (.sql format)')
    parser.add_argument('--db_path', type=str, required=True, help='Database directory path')
    parser.add_argument('--table', type=str, required=True, help='Table schema file path')
    parser.add_argument('--mode', type=str, default='all_metrics',
                        choices=['greedy_search', 'major_voting', 'pass_at_k', 'all_metrics'])
    parser.add_argument('--sampling_num', type=int, default=None,
                        help='Number of samples to use (e.g., 4, 8, 16)')
    parser.add_argument('--k', type=int, default=None, help='k value for pass@k')
    parser.add_argument('--save_dir', type=str, default='spider',
                        help='Directory to save detailed error analysis files')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of samples to evaluate')
    parser.add_argument('--num_cpus', type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument('--timeout', type=int, default=DEFAULT_TIMEOUT)
    return parser.parse_args()


def format_sql(sql):
    """Format SQL for evaluation."""
    sql = sql.strip()
    # Remove multi-line comments /* ... */
    sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
    # Remove single-line comments --
    sql = re.sub(r'--.*$', '', sql, flags=re.MULTILINE)
    # Normalize whitespace
    sql = sql.replace("\n", " ").replace("\t", " ")
    sql = sql.strip()

    if sql == "":
        sql = "Error SQL"
    return sql


def load_spider_data(gold_file, pred_file, db_path, limit=None):
    """
    Load Spider dataset for evaluation.

    Returns:
        db_files: List of database file paths
        pred_sqls_list: List of lists of predicted SQLs
        gold_sqls: List of gold SQLs
        db_ids: List of database IDs (for metadata)
        questions: List of questions when present in prediction file
        exec_infos_list: List of lists of cached exec_infos (if available, else None)
    """
    # Load gold file (Spider format: "sql\tdb_id" per line)
    gold_lines = open(gold_file).readlines()
    gold_sqls_all = [line.split("\t")[0].strip() for line in gold_lines]
    db_ids_all = [line.split("\t")[1].strip() for line in gold_lines]

    # Load predictions
    pred_results = json.load(open(pred_file))

    # Apply limit
    if limit is not None and limit > 0:
        gold_sqls_all = gold_sqls_all[:limit]
        db_ids_all = db_ids_all[:limit]
        pred_results = pred_results[:limit]
        print(f"[INFO] Limited to first {limit} samples")

    # Handle partial datasets: match prediction count
    if len(pred_results) != len(gold_sqls_all):
        print(f"[INFO] Pred file has {len(pred_results)} entries, gold file has {len(gold_sqls_all)} entries")
        if len(pred_results) < len(gold_sqls_all):
            print(f"[INFO] Truncating gold to first {len(pred_results)} entries")
            gold_sqls = gold_sqls_all[:len(pred_results)]
            db_ids = db_ids_all[:len(pred_results)]
        else:
            print(f"[WARN] Pred file has more entries than gold - using all gold entries")
            gold_sqls = gold_sqls_all
            db_ids = db_ids_all
    else:
        gold_sqls = gold_sqls_all
        db_ids = db_ids_all

    # Build database file paths
    db_files = [
        os.path.join(db_path, db_id, db_id + ".sqlite")
        for db_id in db_ids
    ]

    # Extract predictions
    pred_sql_key = "pred_sqls" if "pred_sqls" in pred_results[0] else "responses"
    pred_sqls_list = [
        [format_sql(sql) for sql in res[pred_sql_key]]
        for res in pred_results
    ]
    questions = [res.get("question", "") for res in pred_results]

    # Extract cached exec_infos if available (from checkpoint extraction)
    exec_infos_list = None
    if pred_results and "exec_infos" in pred_results[0]:
        exec_infos_list = [res.get("exec_infos", []) for res in pred_results]
        # Validate that exec_infos have actual results
        has_valid_cache = False
        for infos in exec_infos_list:
            if infos and any(info.get('result') is not None for info in infos):
                has_valid_cache = True
                break
        if has_valid_cache:
            print(f"[INFO] Found cached execution results in prediction file")
        else:
            exec_infos_list = None  # No valid cache

    return db_files, pred_sqls_list, gold_sqls, db_ids, questions, exec_infos_list


def save_error_details(results, gold_sqls, db_files, pred_sqls_list, pred_file, save_dir):
    """Save detailed error analysis files."""
    import pandas as pd

    os.makedirs(save_dir, exist_ok=True)
    file_prefix = os.path.basename(pred_file).rsplit('.', 1)[0]

    per_question_correctness = results['per_question_correctness']

    # Greedy errors
    failed_indices = []
    failed_details = []
    for idx in range(results['num_questions']):
        is_correct = per_question_correctness[idx][0] if per_question_correctness[idx] else False
        if not is_correct:
            failed_indices.append(idx)
            failed_details.append({
                'question_id': idx,
                'gold_sql': gold_sqls[idx],
                'predicted_sql': pred_sqls_list[idx][0] if pred_sqls_list[idx] else "",
                'db_file': db_files[idx]
            })

    # Save indices
    index_file = os.path.join(save_dir, f"{file_prefix}_greedy_exec0_index.txt")
    with open(index_file, 'w') as f:
        json.dump(failed_indices, f)

    # Save details CSV
    if failed_details:
        details_file = os.path.join(save_dir, f"{file_prefix}_greedy_exec0_details.csv")
        pd.DataFrame(failed_details).to_csv(details_file, index=False)
        print(f"Saved {len(failed_details)} failed examples to {details_file}")


def save_summary(results, pred_file, save_dir, report_style="all"):
    """Save all metrics summary to file."""
    os.makedirs(save_dir, exist_ok=True)
    summary_file = pred_file.rsplit('.', 1)[0] + "_all_metrics_summary.txt"

    def _write_mode_summary(f, metrics, title):
        metric_ks = sorted(
            [int(key.split('_')[-1]) for key in metrics if key.startswith('major_voting_')],
            reverse=True,
        )
        avg_ks = sorted(
            [int(key.split('_')[-1]) for key in metrics if key.startswith('avg_at_')],
            reverse=True,
        )
        all_ks = sorted(
            [int(key.split('_')[-1]) for key in metrics if key.startswith('all_at_')],
            reverse=True,
        )
        pass_ks = sorted(
            [int(key.split('_')[-1]) for key in metrics if key.startswith('pass_at_')],
            reverse=True,
        )
        single_turn_ks = sorted(k for k in metric_ks if k in avg_ks and k in all_ks and k in pass_ks)

        f.write(f"{title}\n")
        f.write("-" * 80 + "\n")
        if report_style == "single_turn":
            for k in single_turn_ks:
                avg_key = f'avg_at_{k}'
                all_key = f'all_at_{k}'
                maj_key = f'major_voting_{k}'
                pass_key = f'pass_at_{k}'
                f.write(
                    f"K={k:<2d}: Avg@{k}={metrics[avg_key]:.4f} ({metrics[avg_key]*100:.2f}%)  "
                    f"All@{k}={metrics[all_key]:.4f} ({metrics[all_key]*100:.2f}%)  "
                    f"Maj@{k}={metrics[maj_key]:.4f} ({metrics[maj_key]*100:.2f}%)  "
                    f"Pass@{k}={metrics[pass_key]:.4f} ({metrics[pass_key]*100:.2f}%)\n"
                )
        else:
            f.write(f"Greedy Search:        {metrics['greedy']:.4f} ({metrics['greedy']*100:.2f}%)\n")

        if report_style == "all":
            f.write("\nAvg@k:\n")
            for k in avg_ks:
                key = f'avg_at_{k}'
                f.write(f"  k={k:2d}:  {metrics[key]:.4f} ({metrics[key]*100:.2f}%)\n")

            f.write("\nAll@k:\n")
            for k in all_ks:
                key = f'all_at_{k}'
                f.write(f"  k={k:2d}:  {metrics[key]:.4f} ({metrics[key]*100:.2f}%)\n")

            f.write("\nMajor Voting:\n")
            for k in metric_ks:
                key = f'major_voting_{k}'
                if key in metrics:
                    f.write(f"  k={k:2d}:  {metrics[key]:.4f} ({metrics[key]*100:.2f}%)\n")

        if report_style != "single_turn":
            f.write("\nPass@k:\n")
            for k in pass_ks:
                key = f'pass_at_{k}'
                if key in metrics:
                    f.write(f"  k={k:2d}:  {metrics[key]:.4f} ({metrics[key]*100:.2f}%)\n")
        f.write("\n")

    with open(summary_file, 'w') as f:
        f.write("ALL METRICS EVALUATION SUMMARY (Spider)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total questions: {results['num_questions']}\n")
        f.write(f"Candidates per question: min={results['min_candidates']}, max={results['max_candidates']}\n")
        f.write("=" * 80 + "\n\n")
        _write_mode_summary(f, get_metrics_for_mode(results, "strict"), "Strict Metrics (Column Order Sensitive)")
        _write_mode_summary(f, get_metrics_for_mode(results, "permute"), "Permute Metrics (Column Permutation Allowed)")

    print(f"Summary saved to: {summary_file}")
    return summary_file


def run_spider_eval(gold_file, pred_file, db_path, table, mode='all_metrics', save_pred_sqls=False,
                    save_dir='spider', num_cpus=DEFAULT_NUM_WORKERS, timeout=DEFAULT_TIMEOUT,
                    sampling_num=None, k=None, limit=None, report_style="all"):
    """
    Main evaluation function for Spider dataset.

    Uses unified sql_execution.run_all_metrics() for all evaluation logic.
    Automatically uses cached execution results from checkpoints if available.
    """
    # Load data (now includes exec_infos_list if available)
    db_files, pred_sqls_list, gold_sqls, db_ids, questions, exec_infos_list = load_spider_data(
        gold_file, pred_file, db_path, limit
    )

    print(f"\n[Evaluation] Running all_metrics evaluation...")
    print(f"  Questions: {len(db_files)}")
    print(f"  Sampling num: {sampling_num}")
    if exec_infos_list is not None:
        print(f"  Using cached exec results: YES (skipping SQL re-execution)")

    from utils.eval.grid_eval import load_or_execute_gold_results
    dataset_name = "spider-test" if os.path.basename(gold_file) == "test_gold.sql" else "spider-dev"
    cached_gold_results = load_or_execute_gold_results(
        dataset=dataset_name,
        db_files=db_files,
        gold_sqls=gold_sqls,
        num_workers=num_cpus,
        timeout=timeout,
    )

    # Run unified evaluation with cached results if available
    # Note: Spider uses permute_columns=False by default for fast comparison
    # Set permute_columns=True if you need precise column-order-independent matching
    results = run_all_metrics(
        db_files=db_files,
        pred_sqls_list=pred_sqls_list,
        gold_sqls=gold_sqls,
        sampling_num=sampling_num,
        num_cpus=num_cpus,
        timeout=timeout,
        permute_columns=False,  # Set True for precise comparison
        cached_exec_results=exec_infos_list,
        cached_gold_results=cached_gold_results,
    )

    # Print results
    print_all_metrics(results, dataset_name="Spider", report_style=report_style)

    # Save first-candidate error details only when greedy is part of the report.
    if report_style != "single_turn":
        save_error_details(results, gold_sqls, db_files, pred_sqls_list, pred_file, save_dir)

    # Save summary
    save_summary(results, pred_file, save_dir, report_style=report_style)
    if report_style == "single_turn":
        strict_metrics = get_metrics_for_mode(results, "strict")
        detail_k = 16 if "pass_at_16" in strict_metrics else max(
            [int(key.split("_")[-1]) for key in strict_metrics if key.startswith("pass_at_")],
            default=sampling_num or 16,
        )
        save_partial_pass_details(
            results,
            pred_file,
            questions=questions,
            db_ids=db_ids,
            gold_sqls=gold_sqls,
            k=detail_k,
            mode="strict",
        )

    # Return for backward compatibility
    if mode == 'greedy_search':
        return results['greedy'], [sqls[0] for sqls in pred_sqls_list]
    elif mode == 'major_voting':
        metric_key = f'major_voting_{sampling_num or 16}'
        if metric_key in results:
            return results[metric_key], None
        fallback_keys = sorted(
            [key for key in results if key.startswith('major_voting_')],
            key=lambda key: int(key.split('_')[-1]),
            reverse=True,
        )
        return (results[fallback_keys[0]] if fallback_keys else results['greedy']), None
    elif mode == 'pass_at_k':
        metric_key = f'pass_at_{k or 16}'
        if metric_key in results:
            return results[metric_key], None
        fallback_keys = sorted(
            [key for key in results if key.startswith('pass_at_')],
            key=lambda key: int(key.split('_')[-1]),
            reverse=True,
        )
        return (results[fallback_keys[0]] if fallback_keys else results['greedy']), None
    else:  # all_metrics
        return results, None


def main():
    opt = parse_option()

    print(f"Starting Spider evaluation...")
    print(f"Gold file: {opt.gold}")
    print(f"Pred file: {opt.pred}")
    print(f"DB path: {opt.db_path}")
    print(f"Table file: {opt.table}")
    print(f"Mode: {opt.mode}")
    print(f"Sampling num: {opt.sampling_num}")
    print(f"k: {opt.k}")
    print(f"Save dir: {opt.save_dir}")
    print(f"Limit: {opt.limit}")
    sys.stdout.flush()

    run_spider_eval(
        gold_file=opt.gold,
        pred_file=opt.pred,
        db_path=opt.db_path,
        table=opt.table,
        mode=opt.mode,
        save_pred_sqls=False,
        save_dir=opt.save_dir,
        num_cpus=opt.num_cpus,
        timeout=opt.timeout,
        sampling_num=opt.sampling_num,
        k=opt.k,
        limit=opt.limit,
    )


if __name__ == "__main__":
    main()
