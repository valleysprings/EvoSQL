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

def pass_at_k_evaluation_variable(db_files, per_question_pred_sqls, gold_sqls, k, plug_value=False, keep_distinct=False, num_cpus=32, timeout=30):
    """
    Pass@k evaluation with variable-length candidate support.
    Each question uses min(k, its_candidate_count) predictions.
    """
    global execution_results

    total_questions = len(db_files)
    per_question_counts = [len(preds) for preds in per_question_pred_sqls]
    n_capped = sum(1 for c in per_question_counts if c < k)

    print(f"Starting pass@{k} evaluation with {total_questions} questions")
    print(f"Candidates per question: min={min(per_question_counts)}, max={max(per_question_counts)}")
    if n_capped > 0:
        print(f"Note: {n_capped} questions have fewer than {k} candidates")

    # Prepare all evaluation tasks with variable length per question
    eval_tasks = []
    task_to_question = []  # Map task index to question index
    for question_idx in range(total_questions):
        db_file = db_files[question_idx]
        gold_sql = gold_sqls[question_idx]
        actual_k = min(k, per_question_counts[question_idx])
        k_predictions = per_question_pred_sqls[question_idx][:actual_k]

        for pred_sql in k_predictions:
            data_idx = len(eval_tasks)
            eval_tasks.append((data_idx, db_file, pred_sql, gold_sql))
            task_to_question.append(question_idx)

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
    q_passed = {q_idx: False for q_idx in range(total_questions)}
    for i, res in enumerate(execution_results):
        q_idx = task_to_question[i]
        if res["match_result"] == 1:
            q_passed[q_idx] = True

    correct_count = sum(q_passed.values())
    pass_k_accuracy = correct_count / total_questions if total_questions > 0 else 0.0

    # Build pass_k_results
    pass_k_results = []
    for question_idx in range(total_questions):
        actual_k = min(k, per_question_counts[question_idx])
        k_predictions = per_question_pred_sqls[question_idx][:actual_k]
        pass_k_results.append({
            "question_idx": question_idx,
            "passed": q_passed[question_idx],
            "k_predictions": k_predictions
        })

    print(f"\n{'='*50}")
    print(f"Pass@{k} Evaluation Results:")
    print(f"Total questions: {total_questions}")
    print(f"Questions passed: {correct_count}")
    print(f"Pass@{k} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%)")
    if n_capped > 0:
        print(f"({n_capped} questions used fewer than {k} samples)")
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

def run_spider_eval(gold_file, pred_file, db_path, table, mode, save_pred_sqls, save_dir, sampling_num=None, k=None, limit=None):
    # assert mode in ["greedy_search", "major_voting"]
    gold_lines = open(gold_file).readlines()
    gold_sqls_all = [line.split("\t")[0].strip() for line in gold_lines]
    db_ids_all = [line.split("\t")[1].strip() for line in gold_lines]
    pred = json.load(open(pred_file))
    pred_sql_key = "pred_sqls"
    # pred_sql_key = "responses"

    # Apply limit if specified
    if limit is not None and limit > 0:
        gold_sqls_all = gold_sqls_all[:limit]
        db_ids_all = db_ids_all[:limit]
        pred = pred[:limit]
        print(f"[INFO] Limited to first {limit} samples")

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

        # Get per-question candidate counts (variable length)
        per_question_counts = [len(pred_data[pred_sql_key]) for pred_data in pred]
        min_count = min(per_question_counts)
        max_count = max(per_question_counts)
        print(f"Candidates per question: min={min_count}, max={max_count}")

        # Build per-question predictions (each question uses its own candidate count)
        per_question_pred_sqls = []
        for pred_data in pred:
            sqls = pred_data[pred_sql_key]
            formatted_preds = [format_sql(pred_sql) for pred_sql in sqls]
            per_question_pred_sqls.append(formatted_preds)

        assert len(per_question_pred_sqls) == len(db_files) == len(gold_sqls)

        # Perform pass@k evaluation with variable length support
        pass_k_results, pass_k_accuracy = pass_at_k_evaluation_variable(
            db_files, per_question_pred_sqls, gold_sqls, k,
            plug_value=False, keep_distinct=False, num_cpus=32, timeout=30
        )

        # Save detailed results
        if save_pred_sqls:
            results_data = {
                "pass_at_k_accuracy": pass_k_accuracy,
                "k": k,
                "candidates_min": min_count,
                "candidates_max": max_count,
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
            f.write(f"Candidates per question: min={min_count}, max={max_count}\n")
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

        # Get per-question candidate counts (may vary)
        per_question_pred_sqls = []
        per_question_counts = []
        for pred_data in pred:
            sqls = pred_data[pred_sql_key]
            per_question_pred_sqls.append([format_sql(sql) for sql in sqls])
            per_question_counts.append(len(sqls))

        min_count = min(per_question_counts)
        max_count = max(per_question_counts)
        print(f"Candidates per question: min={min_count}, max={max_count}")

        print(f"\n{'='*80}")
        print(f"Running ALL METRICS evaluation")
        print(f"This will compute: greedy, major_voting(4,8,16), pass@k(1,4,8,16)")
        print(f"Note: Each question uses min(k, its_candidate_count) samples")
        print(f"{'='*80}\n")

        # Prepare data structures - only use questions we have predictions for
        num_pred = len(pred)
        db_files_single = db_files[:num_pred]  # Only use db_files for questions we have predictions
        gold_sqls_subset = gold_sqls[:num_pred]  # Only use gold SQLs for questions we have predictions

        # First, execute ALL pred SQLs and cache results
        # Note: pred_sqls are already top-k valid candidates sorted by confidence
        print(f"\n[1/4] Executing all pred SQL queries in parallel...")
        all_db_files = []
        all_pred_sqls = []
        question_boundaries = [0]  # Start indices for each question
        for q_idx, sqls in enumerate(per_question_pred_sqls):
            db_file = db_files_single[q_idx]
            all_db_files.extend([db_file] * len(sqls))
            all_pred_sqls.extend(sqls)
            question_boundaries.append(question_boundaries[-1] + len(sqls))

        # Execute all pred SQLs
        global execution_results
        execution_results = []
        execute_sqls_parallel(all_db_files, all_pred_sqls, num_cpus=32, timeout=30)
        execution_results = sorted(execution_results, key=lambda x: x['data_idx'])
        print(f"Completed {len(execution_results)} pred SQL executions")

        # Organize pred execution results by question
        per_question_exec_results = []
        for q_idx in range(num_pred):
            start = question_boundaries[q_idx]
            end = question_boundaries[q_idx + 1]
            per_question_exec_results.append(execution_results[start:end])

        # Execute gold SQLs once (for greedy, major voting, and pass@k)
        print("Executing gold SQLs...")
        execution_results = []
        execute_sqls_parallel(db_files_single, gold_sqls_subset, num_cpus=32, timeout=30)
        gold_exec_results = sorted(execution_results, key=lambda x: x['data_idx'])
        print(f"Completed {len(gold_exec_results)} gold SQL executions")

        # Build per-question correctness: compare each pred result with gold result
        # per_question_correctness[q_idx] = list of bools (one per pred)
        # pred_sqls are already top-k valid, so per_question_counts IS the valid count
        per_question_correctness = []
        for q_idx in range(num_pred):
            gold_result = gold_exec_results[q_idx].get("query_result") if gold_exec_results[q_idx].get("valid") else None
            pred_results_q = per_question_exec_results[q_idx]
            correctness_list = []
            for pred_res in pred_results_q:
                if pred_res.get("valid") and gold_result is not None:
                    is_correct = pred_res.get("query_result") == gold_result
                else:
                    is_correct = False
                correctness_list.append(is_correct)
            per_question_correctness.append(correctness_list)

        results_summary = {}

        # 1. Greedy Search (first SQL of each question) - using cached results
        print(f"\n[2/4] Computing Greedy Search accuracy...")
        greedy_correct = sum(1 for q_idx in range(num_pred) if per_question_correctness[q_idx] and per_question_correctness[q_idx][0])
        greedy_accuracy = greedy_correct / num_pred
        results_summary['greedy'] = greedy_accuracy
        print(f"✓ Greedy Search Accuracy: {greedy_accuracy:.4f} ({greedy_accuracy*100:.2f}%)")

        # Save greedy search error details
        greedy_evaluation_results = []
        for q_idx in range(num_pred):
            greedy_evaluation_results.append({
                "question_id": q_idx,
                "pred_sql": per_question_pred_sqls[q_idx][0] if per_question_pred_sqls[q_idx] else "",
                "gold_sql": gold_sqls_subset[q_idx],
                "db_file": db_files_single[q_idx],
                "correctness": 1 if (per_question_correctness[q_idx] and per_question_correctness[q_idx][0]) else 0
            })
        save_error_details(greedy_evaluation_results, pred_file, "greedy_search", save_dir)

        # 2. Major Voting for k=[4, 8, 16]
        # pred_sqls are already top-k valid candidates sorted by confidence
        print(f"\n[3/4] Computing Major Voting for k=4,8,16...")
        for k_val in [4, 8, 16]:
            n_capped = 0  # Count questions using fewer than k_val candidates
            mj_pred_exec_results = []  # Store the execution result of selected SQL

            for q_idx in range(num_pred):
                actual_k = min(k_val, per_question_counts[q_idx])
                if actual_k < k_val:
                    n_capped += 1

                # Get top-k execution results (pred_sqls are already valid)
                exec_results = per_question_exec_results[q_idx][:actual_k]
                # Filter for successfully executed (in case some fail on eval db)
                valid_results = [res for res in exec_results if res.get("valid", False)]

                if not valid_results:
                    mj_exec_result = None
                else:
                    # Perform major voting on execution results
                    major_voting_counting = dict()
                    for res in valid_results:
                        result_key = res.get("query_result")
                        if result_key in major_voting_counting:
                            major_voting_counting[result_key]["votes"] += 1
                        else:
                            major_voting_counting[result_key] = {"votes": 1, "result": result_key}
                    major_vote = max(major_voting_counting.values(), key=lambda x: x["votes"])
                    mj_exec_result = major_vote["result"]

                mj_pred_exec_results.append(mj_exec_result)

            # Evaluate major voting results using cached gold results
            mj_evaluation_results = []
            correct_count = 0
            for q_idx in range(num_pred):
                gold_result = gold_exec_results[q_idx].get("query_result") if gold_exec_results[q_idx].get("valid") else None
                mj_result = mj_pred_exec_results[q_idx]
                if mj_result is not None and gold_result is not None:
                    correctness = 1 if mj_result == gold_result else 0
                else:
                    correctness = 0
                if correctness:
                    correct_count += 1
                mj_evaluation_results.append({
                    "question_id": q_idx,
                    "pred_sql": per_question_pred_sqls[q_idx][0] if per_question_pred_sqls[q_idx] else "",
                    "gold_sql": gold_sqls_subset[q_idx],
                    "db_file": db_files_single[q_idx],
                    "correctness": correctness
                })

            mv_accuracy = correct_count / num_pred
            results_summary[f'major_voting_{k_val}'] = mv_accuracy
            if n_capped > 0:
                print(f"✓ Major Voting (k={k_val:2d}) Accuracy: {mv_accuracy:.4f} ({mv_accuracy*100:.2f}%) [{n_capped} questions used fewer samples]")
            else:
                print(f"✓ Major Voting (k={k_val:2d}) Accuracy: {mv_accuracy:.4f} ({mv_accuracy*100:.2f}%)")
            save_error_details(mj_evaluation_results, pred_file, f"major_voting_{k_val}", save_dir)

        # 3. Pass@k for k=[1, 4, 8, 16]
        # Using cached correctness computed above
        print(f"\n[4/4] Computing Pass@k for k=1,4,8,16...")

        for k_val in [1, 4, 8, 16]:
            n_capped = 0
            q_passed = {}

            for q_idx in range(num_pred):
                actual_k = min(k_val, per_question_counts[q_idx])
                if actual_k < k_val:
                    n_capped += 1

                # Check if any of top-k predictions is correct
                k_correctness = per_question_correctness[q_idx][:actual_k]
                q_passed[q_idx] = any(k_correctness)

            passed_count = sum(q_passed.values())
            pass_k_accuracy = passed_count / num_pred
            results_summary[f'pass_at_{k_val}'] = pass_k_accuracy
            if n_capped > 0:
                print(f"✓ Pass@{k_val:2d} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%) [{n_capped} questions used fewer samples]")
            else:
                print(f"✓ Pass@{k_val:2d} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%)")

            # Build pass_k_evaluation_results for error saving
            pass_k_evaluation_results = []
            for q_idx in range(num_pred):
                pass_k_evaluation_results.append({
                    "question_id": q_idx,
                    "pred_sql": per_question_pred_sqls[q_idx][0],
                    "gold_sql": gold_sqls_subset[q_idx],
                    "db_file": db_files_single[q_idx],
                    "correctness": 1 if q_passed[q_idx] else 0
                })
            save_error_details(pass_k_evaluation_results, pred_file, f"pass_at_{k_val}", save_dir)

        # Print final summary
        print(f"\n{'='*80}")
        print(f"FINAL RESULTS SUMMARY (candidates: min={min_count}, max={max_count})")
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
            f.write(f"Candidates per question: min={min_count}, max={max_count}\n")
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
    parser.add_argument('--limit', type = int, default = None, help = "Limit number of samples to evaluate (for quick testing)")
    opt = parser.parse_args()

    run_spider_eval(opt.gold, opt.pred, opt.db_path, opt.table, opt.mode, opt.save_pred_sqls, opt.save_dir, opt.sampling_num, opt.k, opt.limit)