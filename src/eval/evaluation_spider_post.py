import json
import argparse
import os
import random
import re

from evaluation_spider import evaluate, build_foreign_key_map_from_json
import sqlite3
from func_timeout import func_timeout, FunctionTimedOut
import multiprocessing as mp
import sys

random.seed(42)

execution_results = None

def execute_sql(data_idx, db_file, sql):
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(sql)
        execution_res = cursor.fetchall()
        execution_res = frozenset(execution_res) # make set hashable
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, execution_res, 1
    except:
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, None, 0

def execute_sql_wrapper(data_idx, db_file, sql, timeout):
    try:
        res = func_timeout(timeout, execute_sql, args=(data_idx, db_file, sql))
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        print(f"Data index:{data_idx}\nSQL:\n{sql}\nTime Out!")
        print("-"*30)
        res = (data_idx, db_file, sql, None, 0)
    except Exception as e:
        res = (data_idx, db_file, sql, None, 0)
    return res

def execute_callback_execute_sqls(result):
    data_idx, db_file, sql, query_result, valid = result
    print('Done:', data_idx) # Print the progress

    execution_results.append(
        {
            "data_idx": data_idx,
            "db_file": db_file,
            "sql": sql,
            "query_result": query_result,
            "valid": valid
        }
    )

def execute_sqls_parallel(db_files, sqls, num_cpus=1, timeout=1):
    pool = mp.Pool(processes=num_cpus)
    for data_idx, db_file, sql in zip(list(range(len(sqls))), db_files, sqls):
        pool.apply_async(execute_sql_wrapper, args=(data_idx, db_file, sql, timeout), callback=execute_callback_execute_sqls)
    pool.close()
    pool.join()

def mark_invalid_sqls(db_files, sqls, num_cpus=32, timeout=30):
    global execution_results
    execution_results = []
    execute_sqls_parallel(db_files, sqls, num_cpus=num_cpus, timeout=timeout)
    execution_results = sorted(execution_results, key=lambda x:x['data_idx'])

    for idx, res in enumerate(execution_results):
        if res["valid"] == 0:
            sqls[idx] = "Error SQL"
    return sqls

def major_voting(db_files, pred_sqls, sampling_num, return_random_one_when_all_errors=True, num_cpus=32, timeout=30):
    global execution_results
    mj_pred_sqls = []
    execution_results = []
    # execute all sampled SQL queries to obtain their execution results
    execute_sqls_parallel(db_files, pred_sqls, num_cpus=num_cpus, timeout=timeout)
    execution_results = sorted(execution_results, key=lambda x:x['data_idx'])
    print("len(execution_results):", len(execution_results))

    # perform major voting
    for result_idx in range(0, len(execution_results), sampling_num):
        major_voting_counting = dict()
        execution_results_of_one_sample = execution_results[result_idx: result_idx + sampling_num]

        # if no predicted SQLs are valid
        if sum([res["valid"] for res in execution_results_of_one_sample]) == 0:
            if return_random_one_when_all_errors:
                mj_pred_sql = random.choice(execution_results_of_one_sample)["sql"] # select a random one to return
            else:
                mj_pred_sql = "Error SQL"
            mj_pred_sqls.append(mj_pred_sql)
            continue

        for res in execution_results_of_one_sample:
            if res["valid"] == 1: # skip invalid SQLs
                if res["query_result"] in major_voting_counting:
                    major_voting_counting[res["query_result"]]["votes"] += 1
                else:
                    major_voting_counting[res["query_result"]] = {"votes": 1, "sql": res["sql"]}

        # find the SQL with the max votes
        major_vote = max(major_voting_counting.values(), key=lambda x: x["votes"])
        mj_pred_sql = major_vote["sql"]
        mj_pred_sqls.append(mj_pred_sql)

    return mj_pred_sqls

def eval_exec_match_wrapper(data_idx, db_file, pred_sql, gold_sql, plug_value, keep_distinct):
    """Wrapper for eval_exec_match to be used in multiprocessing"""
    from spider_evaluations.src.exec_eval import eval_exec_match
    try:
        result = eval_exec_match(db_file, pred_sql, gold_sql, plug_value, keep_distinct, False)
        return data_idx, result
    except Exception as e:
        return data_idx, 0

def eval_exec_match_with_timeout(data_idx, db_file, pred_sql, gold_sql, plug_value, keep_distinct, timeout):
    """Wrapper with timeout support"""
    try:
        res = func_timeout(timeout, eval_exec_match_wrapper, args=(data_idx, db_file, pred_sql, gold_sql, plug_value, keep_distinct))
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        print(f"Data index:{data_idx} - Evaluation timed out!")
        res = (data_idx, 0)
    except Exception as e:
        res = (data_idx, 0)
    return res

def execute_callback_eval_exec_match(result):
    """Callback for eval_exec_match results"""
    data_idx, match_result = result
    print('Done:', data_idx)
    execution_results.append({
        "data_idx": data_idx,
        "match_result": match_result
    })

def save_error_details(evaluation_results, pred_file, mode_name, save_dir):
    """
    Save detailed error analysis files similar to Spider evaluation.

    Args:
        evaluation_results: List of evaluation results with 'correctness' key (0 or 1)
        pred_file: Path to prediction file
        mode_name: Name of the evaluation mode (e.g., 'greedy_search', 'major_voting_4', 'pass_at_k_1')
        save_dir: Directory to save error files
    """
    import pandas as pd

    # Create save directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Get file prefix from pred_file (e.g., 'spiderdev-dp-qwen3b_origin-generated_sql')
    file_prefix = os.path.basename(pred_file).rsplit('.', 1)[0]
    name = f"{file_prefix}_pred_{mode_name}_sqls"

    # Collect failed examples
    failed_indices = []
    failed_details = []

    for idx, res in enumerate(evaluation_results):
        if res.get("correctness", 0) == 0:
            failed_indices.append(idx)
            failed_details.append({
                'question_id': idx,
                'pred_sql': res.get("pred_sql", ""),
                'gold_sql': res.get("gold_sql", ""),
                'db_file': res.get("db_file", ""),
                'is_correct': 'False'
            })

    # Save failed indices
    index_file = os.path.join(save_dir, name + '_exec0_index.txt')
    with open(index_file, 'w') as f:
        json.dump(failed_indices, f)

    # Save failed details as CSV
    if failed_details:
        details_file = os.path.join(save_dir, name + '_exec0_details.csv')
        df = pd.DataFrame(failed_details)
        df.to_csv(details_file, index=False)
        print(f"Saved {len(failed_details)} failed examples to {details_file}")

    print(f"Error analysis saved to {save_dir}/")
    print(f"  - Indices: {index_file}")
    if failed_details:
        print(f"  - Details: {details_file}")

def pass_at_k_evaluation(db_files, per_question_pred_sqls, gold_sqls, sampling_num, k, plug_value=False, keep_distinct=False, num_cpus=32, timeout=30):
    """
    Pass@k evaluation using parallel execution with eval_exec_match for accuracy.
    """
    global execution_results

    total_questions = len(db_files)
    print(f"Starting pass@{k} evaluation with {total_questions} questions")
    print(f"Sampling num: {sampling_num}, k: {k}")

    # Prepare all (question_idx, pred_idx_in_k, db_file, pred_sql, gold_sql) tuples
    eval_tasks = []
    for question_idx in range(total_questions):
        db_file = db_files[question_idx]
        gold_sql = gold_sqls[question_idx]
        k_predictions = per_question_pred_sqls[question_idx][:k]

        for pred_idx_in_k, pred_sql in enumerate(k_predictions):
            # data_idx encodes both question_idx and pred_idx_in_k
            data_idx = question_idx * k + pred_idx_in_k
            eval_tasks.append((data_idx, db_file, pred_sql, gold_sql))

    print(f"Evaluating {len(eval_tasks)} prediction-gold pairs in parallel...")

    # Execute all eval_exec_match calls in parallel
    execution_results = []
    pool = mp.Pool(processes=num_cpus)
    for data_idx, db_file, pred_sql, gold_sql in eval_tasks:
        pool.apply_async(
            eval_exec_match_with_timeout,
            args=(data_idx, db_file, pred_sql, gold_sql, plug_value, keep_distinct, timeout),
            callback=execute_callback_eval_exec_match
        )
    pool.close()
    pool.join()

    # Sort results by data_idx
    execution_results = sorted(execution_results, key=lambda x: x['data_idx'])
    print(f"Evaluation completed: {len(execution_results)} results")

    # Process results to determine pass@k for each question
    pass_k_results = []
    correct_count = 0

    for question_idx in range(total_questions):
        k_predictions = per_question_pred_sqls[question_idx][:k]
        question_passed = False

        # Check if any of the k predictions matched
        for pred_idx_in_k in range(len(k_predictions)):
            result_idx = question_idx * k + pred_idx_in_k
            if result_idx < len(execution_results):
                match_result = execution_results[result_idx]["match_result"]
                if match_result == 1:
                    question_passed = True
                    break

        if question_passed:
            correct_count += 1

        pass_k_results.append({
            "question_idx": question_idx,
            "passed": question_passed,
            "k_predictions": k_predictions
        })

    pass_k_accuracy = correct_count / total_questions if total_questions > 0 else 0.0

    print(f"\n{'='*50}")
    print(f"Pass@{k} Evaluation Results:")
    print(f"Total questions: {total_questions}")
    print(f"Questions passed: {correct_count}")
    print(f"Pass@{k} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%)")
    print(f"{'='*50}\n")

    return pass_k_results, pass_k_accuracy

def format_sql(sql):
    sql = sql.strip()
    # remove multi-line comments /* ... */
    sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)

    # remove single-line comments --
    sql = re.sub(r'--.*$', '', sql, flags=re.MULTILINE)

    sql = sql.replace("\n", " ").replace("\t", " ")
    sql = sql.strip()

    if sql == "":
        sql = "Error SQL"

    return sql

def run_spider_eval(gold_file, pred_file, db_path, table, mode, save_pred_sqls, save_dir, sampling_num=None, k=None):
    # assert mode in ["greedy_search", "major_voting"]
    gold_lines = open(gold_file).readlines()
    gold_sqls_all = [line.split("\t")[0].strip() for line in gold_lines]
    db_ids_all = [line.split("\t")[1].strip() for line in gold_lines]
    pred = json.load(open(pred_file))
    pred_sql_key = "pred_sqls"
    # pred_sql_key = "responses"

    # Handle partial datasets: truncate gold to match pred length
    if len(pred) != len(gold_sqls_all):
        print(f"[INFO] Pred file has {len(pred)} entries, gold file has {len(gold_sqls_all)} entries")
        if len(pred) < len(gold_sqls_all):
            print(f"[INFO] Truncating gold to first {len(pred)} entries for evaluation")
            gold_sqls = gold_sqls_all[:len(pred)]
            db_ids = db_ids_all[:len(pred)]
        else:
            print(f"[WARN] Pred file has more entries than gold - using all gold entries")
            gold_sqls = gold_sqls_all
            db_ids = db_ids_all
    else:
        gold_sqls = gold_sqls_all
        db_ids = db_ids_all

    # Pre-compute database file paths per question for downstream evaluation
    db_files = [os.path.join(db_path, db_id, db_id + ".sqlite") for db_id in db_ids]

    pred_sqls = []
    if mode == "greedy_search":
        pred_sqls = [pred_data[pred_sql_key][0] for pred_data in pred]
        assert len(pred_sqls) == len(db_ids)
        pred_sqls = mark_invalid_sqls(db_files, pred_sqls)
    elif mode == "major_voting":
        total_sampling_num = len(pred[0][pred_sql_key])
        print(f"total_sampling_num: {total_sampling_num}")

        # Use specified sampling number or default to all samples
        if sampling_num is not None:
            sampling_num = min(sampling_num, total_sampling_num)
            print(f"Using sampling_num: {sampling_num} (specified: {sampling_num}, total available: {total_sampling_num})")
        else:
            sampling_num = total_sampling_num
            print(f"sampling_num: {sampling_num}")

        all_db_files = []
        for db_id in db_ids:
            all_db_files.extend([os.path.join(db_path, db_id, db_id + ".sqlite")] * sampling_num)

        all_pred_sqls = []
        for pred_data in pred:
            # Take only the first sampling_num predictions
            all_pred_sqls.extend(pred_data[pred_sql_key][:sampling_num])
        assert len(all_db_files) == len(all_pred_sqls)

        pred_sqls = major_voting(all_db_files, all_pred_sqls, sampling_num, False, num_cpus=32, timeout=30)
    elif mode == "pass_at_k":
        if k is None:
            raise ValueError("k must be specified for pass_at_k mode")

        total_sampling_num = len(pred[0][pred_sql_key])
        print(f"total_sampling_num: {total_sampling_num}")

        # Use specified sampling number or default to all samples
        if sampling_num is not None:
            sampling_num = min(sampling_num, total_sampling_num)
            print(f"Using sampling_num: {sampling_num} (specified: {sampling_num}, total available: {total_sampling_num})")
        else:
            sampling_num = total_sampling_num
            print(f"sampling_num: {sampling_num}")

        if k > sampling_num:
            print(f"Warning: k={k} is larger than sampling_num={sampling_num}, setting k to {sampling_num}")
            k = sampling_num

        per_question_pred_sqls = []
        for pred_data in pred:
            truncated_preds = pred_data[pred_sql_key][:sampling_num]
            formatted_preds = [format_sql(pred_sql) for pred_sql in truncated_preds]
            per_question_pred_sqls.append(formatted_preds)

        assert len(per_question_pred_sqls) == len(db_files) == len(gold_sqls)

        # Perform true pass@k evaluation without flattening (using parallel execution)
        pass_k_results, pass_k_accuracy = pass_at_k_evaluation(
            db_files, per_question_pred_sqls, gold_sqls, sampling_num, k,
            plug_value=False, keep_distinct=False, num_cpus=32, timeout=30
        )

        # Save detailed results
        if save_pred_sqls:
            results_data = {
                "pass_at_k_accuracy": pass_k_accuracy,
                "k": k,
                "sampling_num": sampling_num,
                "total_questions": len(gold_sqls),
                "detailed_results": pass_k_results
            }
            with open(pred_file[:-5] + f"_pass_at_{k}_results.json", "w", encoding="utf-8") as f:
                f.write(json.dumps(results_data, indent=2, ensure_ascii=False))

        # Create summary file
        summary_file = pred_file.rsplit('.', 1)[0] + f"_pass_at_{k}_summary.txt"
        with open(summary_file, 'w') as f:
            f.write(f"Pass@{k} Evaluation Summary\n")
            f.write(f"="*50 + "\n")
            f.write(f"Total questions: {len(gold_sqls)}\n")
            f.write(f"Questions passed: {sum(1 for r in pass_k_results if r['passed'])}\n")
            f.write(f"Pass@{k} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%)\n")
            f.write(f"Sampling number used: {sampling_num}\n")
            f.write(f"k value: {k}\n")

        print(f"Pass@{k} evaluation completed. Results saved to {summary_file}")

        # Convert pass@k results to evaluation_results format for error detail saving
        # For pass@k, we save which questions failed (all k predictions failed)
        pass_k_evaluation_results = []
        for idx, result in enumerate(pass_k_results):
            pass_k_evaluation_results.append({
                "question_id": idx,
                "pred_sql": result["k_predictions"][0] if result["k_predictions"] else "No SQL",
                "gold_sql": gold_sqls[idx],
                "db_file": db_files[idx],
                "correctness": 1 if result["passed"] else 0
            })

        # Save pass@k error details
        save_error_details(pass_k_evaluation_results, pred_file, f"pass_at_{k}", save_dir)

        # Return early for pass@k mode since we don't need the traditional evaluation
        return
    elif mode == "all_metrics":
        """
        All-in-one evaluation mode: runs greedy, major_voting(4,8,16), and pass@k(1,4,8,16)
        using a single execution to maximize efficiency, similar to BIRD evaluation.
        """
        import pandas as pd
        from spider_evaluations.src.exec_eval import eval_exec_match

        total_sampling_num = len(pred[0][pred_sql_key])
        print(f"total_sampling_num: {total_sampling_num}")

        # Default to using all 16 samples
        if sampling_num is None:
            sampling_num = min(16, total_sampling_num)
        else:
            sampling_num = min(sampling_num, total_sampling_num)

        print(f"\n{'='*80}")
        print(f"Running ALL METRICS evaluation with sampling_num={sampling_num}")
        print(f"This will compute: greedy, major_voting(4,8,16), pass@k(1,4,8,16)")
        print(f"{'='*80}\n")

        # Prepare data structures - only use questions we have predictions for
        num_pred = len(pred)
        db_files_single = db_files[:num_pred]  # Only use db_files for questions we have predictions
        gold_sqls_subset = gold_sqls[:num_pred]  # Only use gold SQLs for questions we have predictions

        per_question_pred_sqls = []
        for pred_data in pred:
            per_question_pred_sqls.append([format_sql(sql) for sql in pred_data[pred_sql_key][:sampling_num]])

        results_summary = {}

        # 1. Greedy Search (first SQL of each question)
        print(f"\n[1/4] Computing Greedy Search accuracy...")
        pred_sqls_greedy = [per_question_pred_sqls[i][0] for i in range(len(per_question_pred_sqls))]
        pred_sqls_greedy = mark_invalid_sqls(db_files_single, pred_sqls_greedy, num_cpus=32, timeout=30)

        # Evaluate greedy using eval_exec_match
        greedy_evaluation_results = []
        for idx, (db_file, pred_sql, gold_sql) in enumerate(zip(db_files_single, pred_sqls_greedy, gold_sqls_subset)):
            try:
                correctness = eval_exec_match(db=db_file, p_str=pred_sql, g_str=gold_sql,
                                             plug_value=False, keep_distinct=False,
                                             progress_bar_for_each_datapoint=False)
            except:
                correctness = 0
            greedy_evaluation_results.append({
                "question_id": idx,
                "pred_sql": pred_sql,
                "gold_sql": gold_sql,
                "db_file": db_file,
                "correctness": correctness
            })

        greedy_accuracy = sum(res["correctness"] for res in greedy_evaluation_results) / len(greedy_evaluation_results)
        results_summary['greedy'] = greedy_accuracy
        print(f"✓ Greedy Search Accuracy: {greedy_accuracy:.4f} ({greedy_accuracy*100:.2f}%)")
        save_error_details(greedy_evaluation_results, pred_file, "greedy_search", save_dir)

        # 2. Major Voting for k=[4, 8, 16]
        print(f"\n[2/4] Computing Major Voting for k=4,8,16...")
        for k_val in [4, 8, 16]:
            if k_val > sampling_num:
                continue

            # Prepare data for major voting
            all_db_files = []
            all_pred_sqls = []
            for idx, pred_sqls_list in enumerate(per_question_pred_sqls):
                all_db_files.extend([db_files_single[idx]] * k_val)
                all_pred_sqls.extend(pred_sqls_list[:k_val])

            # Perform major voting
            mj_pred_sqls = major_voting(all_db_files, all_pred_sqls, k_val, False, num_cpus=32, timeout=30)

            # Evaluate major voting results
            mj_evaluation_results = []
            for idx, (db_file, pred_sql, gold_sql) in enumerate(zip(db_files_single, mj_pred_sqls, gold_sqls_subset)):
                try:
                    correctness = eval_exec_match(db=db_file, p_str=pred_sql, g_str=gold_sql,
                                                 plug_value=False, keep_distinct=False,
                                                 progress_bar_for_each_datapoint=False)
                except:
                    correctness = 0
                mj_evaluation_results.append({
                    "question_id": idx,
                    "pred_sql": pred_sql,
                    "gold_sql": gold_sql,
                    "db_file": db_file,
                    "correctness": correctness
                })

            mv_accuracy = sum(res["correctness"] for res in mj_evaluation_results) / len(mj_evaluation_results)
            results_summary[f'major_voting_{k_val}'] = mv_accuracy
            print(f"✓ Major Voting (k={k_val:2d}) Accuracy: {mv_accuracy:.4f} ({mv_accuracy*100:.2f}%)")
            save_error_details(mj_evaluation_results, pred_file, f"major_voting_{k_val}", save_dir)

        # 3. Pass@k for k=[1, 4, 8, 16]
        print(f"\n[3/4] Computing Pass@k for k=1,4,8,16...")
        for k_val in [1, 4, 8, 16]:
            if k_val > sampling_num:
                continue

            pass_k_results, pass_k_accuracy = pass_at_k_evaluation(
                db_files_single, per_question_pred_sqls, gold_sqls_subset,
                sampling_num, k_val, plug_value=False, keep_distinct=False,
                num_cpus=32, timeout=30
            )
            results_summary[f'pass_at_{k_val}'] = pass_k_accuracy
            print(f"✓ Pass@{k_val:2d} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%)")

            # Convert pass@k results to evaluation_results format for error detail saving
            pass_k_evaluation_results = []
            for idx, result in enumerate(pass_k_results):
                pass_k_evaluation_results.append({
                    "question_id": idx,
                    "pred_sql": result["k_predictions"][0] if result["k_predictions"] else "No SQL",
                    "gold_sql": gold_sqls_subset[idx],
                    "db_file": db_files_single[idx],
                    "correctness": 1 if result["passed"] else 0
                })
            save_error_details(pass_k_evaluation_results, pred_file, f"pass_at_{k_val}", save_dir)

        # Print final summary
        print(f"\n{'='*80}")
        print(f"FINAL RESULTS SUMMARY (sampling_num={sampling_num})")
        print(f"{'='*80}")
        print(f"Greedy Search:        {results_summary['greedy']:.4f} ({results_summary['greedy']*100:.2f}%)")
        print(f"-"*80)
        for k_val in [4, 8, 16]:
            if f'major_voting_{k_val}' in results_summary:
                acc = results_summary[f'major_voting_{k_val}']
                print(f"Major Voting (k={k_val:2d}):  {acc:.4f} ({acc*100:.2f}%)")
        print(f"-"*80)
        for k_val in [1, 4, 8, 16]:
            if f'pass_at_{k_val}' in results_summary:
                acc = results_summary[f'pass_at_{k_val}']
                print(f"Pass@{k_val:2d}:              {acc:.4f} ({acc*100:.2f}%)")
        print(f"{'='*80}\n")

        # Save summary to file
        summary_file = pred_file.rsplit('.', 1)[0] + "_all_metrics_summary.txt"
        with open(summary_file, 'w') as f:
            f.write(f"ALL METRICS EVALUATION SUMMARY\n")
            f.write(f"{'='*80}\n")
            f.write(f"Sampling number: {sampling_num}\n")
            f.write(f"Total questions evaluated: {num_pred}\n")
            f.write(f"Total gold questions: {len(gold_sqls)}\n")
            f.write(f"{'='*80}\n\n")
            f.write(f"Greedy Search:        {results_summary['greedy']:.4f} ({results_summary['greedy']*100:.2f}%)\n")
            f.write(f"\nMajor Voting:\n")
            for k_val in [4, 8, 16]:
                if f'major_voting_{k_val}' in results_summary:
                    acc = results_summary[f'major_voting_{k_val}']
                    f.write(f"  k={k_val:2d}:  {acc:.4f} ({acc*100:.2f}%)\n")
            f.write(f"\nPass@k:\n")
            for k_val in [1, 4, 8, 16]:
                if f'pass_at_{k_val}' in results_summary:
                    acc = results_summary[f'pass_at_{k_val}']
                    f.write(f"  k={k_val:2d}:  {acc:.4f} ({acc*100:.2f}%)\n")

        print(f"Summary saved to: {summary_file}\n")
        return

    pred_sqls = [format_sql(pred_sql) for pred_sql in pred_sqls]
    assert len(pred_sqls) == len(gold_sqls)

    if save_pred_sqls:
        with open(pred_file[:-5] + f"_pred_{mode}_sqls.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(pred_sqls, indent=2 ,ensure_ascii=False))

    new_txt_file_name = pred_file.rsplit('.', 1)[0]
    pred_txt_file = new_txt_file_name + f"_pred_{mode}_sqls.txt"
    with open(pred_txt_file, 'w') as temp_file:
        for pred_sql in pred_sqls:
            temp_file.write(pred_sql + "\n")
        print(f"Generated prediction file: {pred_txt_file}")

    # Now call the evaluate function from evaluation_spider.py
    print("Starting evaluation...")

    # Build foreign key maps for exact match evaluation
    kmaps = None
    etype = 'all'  # Evaluate both execution and exact match
    if table is not None:
        kmaps = build_foreign_key_map_from_json(table)

    # Call the evaluate function
    evaluate(
        gold=gold_file,
        predict=pred_txt_file,
        db_dir=db_path,
        etype=etype,
        kmaps=kmaps,
        plug_value=False,
        keep_distinct=False,
        progress_bar_for_each_datapoint=False,
        save_dir=save_dir
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', type = str, default = "predict_dev.json")
    parser.add_argument('--gold', type = str, default = "./data/spider/dev_gold.sql")
    parser.add_argument('--db_path', type = str, default = "./data/spider/database/")
    parser.add_argument('--table', type = str, default = "./data/spider/tables.json")
    parser.add_argument('--mode', type = str, default = "greedy_search")
    parser.add_argument('--save_pred_sqls', type = bool, default = False)
    parser.add_argument('--save_dir', type = str, default = "results/eval/spider")
    parser.add_argument('--sampling_num', type = int, default = None, help = "Number of samples to use for major voting (e.g., 4, 8, 16)")
    parser.add_argument('--k', type = int, default = None, help = "k value for pass@k evaluation (e.g., 1, 4, 8)")
    opt = parser.parse_args()

    run_spider_eval(opt.gold, opt.pred, opt.db_path, opt.table, opt.mode, opt.save_pred_sqls, opt.save_dir, opt.sampling_num, opt.k)