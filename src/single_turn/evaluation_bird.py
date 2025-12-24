import sys
import sqlite3
import json
import argparse
import os
from func_timeout import func_timeout, FunctionTimedOut
from tqdm import tqdm
import multiprocessing as mp
import random

random.seed(42)

execution_results = None
evaluation_results = None

def parse_option():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', type = str, default = "predict_dev.json")
    parser.add_argument('--gold', type = str, default = "./bird/dev/dev.json")
    parser.add_argument('--db_path', type = str, default = "./bird/dev/dev_databases")
    parser.add_argument('--mode', type = str, default = "greedy_search", help = "Evaluation mode: greedy_search, major_voting, or pass_at_k")
    parser.add_argument('--sampling_num', type = int, default = None, help = "Number of samples to use for major voting (e.g., 4, 8, 16)")
    parser.add_argument('--k', type = int, default = None, help = "k value for pass@k evaluation (e.g., 1, 4, 8)")
    parser.add_argument('--save_dir', type = str, default = "bird", help = "Directory to save detailed error analysis files")
    parser.add_argument('--limit', type = int, default = None, help = "Limit number of samples to evaluate (for quick testing)")

    opt = parser.parse_args()

    return opt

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

        # if len(execution_res) > 0:
        #     return data_idx, db_file, sql, execution_res, 1
        # elif len(execution_res) == 0:
        #     return data_idx, db_file, sql, execution_res, 0
    except:
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, None, 0

def compare_sql(question_id, db_file, question, ground_truth, pred_sql) :
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    correctness = 0

    try:
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(pred_sql)
        predicted_res = cursor.fetchall()
        cursor.execute(ground_truth)
        ground_truth_res = cursor.fetchall()
        print('Successfully executed')
        if set(predicted_res) == set(ground_truth_res):
            correctness = 1
        conn.rollback()
    except:
        conn.rollback()
    finally:
        conn.close()
    return question_id, db_file, question, ground_truth, pred_sql, correctness

def compare_sql_wrapper(args, timeout):
    '''Wrap execute_sql for timeout'''
    try:
        result = func_timeout(timeout, compare_sql, args=args)
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        result = (*args, 0)
    except Exception as e:
        result = (*args, 0)
    return result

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

def execute_callback_evaluate_sql(result):
    '''Store the execution result in the collection'''
    question_id, db_file, question, ground_truth, pred_sql, correctness = result
    # evaluation_res = dict()
    # evaluation_res['question_id'] = question_id
    # evaluation_res["db_file"] = db_file
    # evaluation_res["question"] = question
    # evaluation_res["ground_truth"] = ground_truth
    # evaluation_res["pred_sql"] = pred_sql
    # evaluation_res["correctness"] = correctness
    evaluation_results.append(
        {
            "question_id": question_id,
            "db_file": db_file,
            "question": question,
            "ground_truth": ground_truth,
            "pred_sql": pred_sql,
            "correctness": correctness
        }
    )

    print('Done:', question_id, correctness) # Print the progress
    sys.stdout.flush()
    sys.stderr.flush()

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

def evaluate_sqls_parallel(db_files, questions, pred_sqls, ground_truth_sqls, num_cpus=1, timeout=1):
    '''Execute the sqls in parallel'''
    pool = mp.Pool(processes=num_cpus)
    for question_id, db_file, question, pred_sql, ground_truth in zip([x for x in range(len(db_files))], db_files, questions, pred_sqls, ground_truth_sqls):
        pool.apply_async(compare_sql_wrapper, args=((question_id, db_file, question, ground_truth, pred_sql), timeout), callback=execute_callback_evaluate_sql)
    pool.close()
    pool.join()

def execute_sqls_parallel(db_files, sqls, num_cpus=1, timeout=1):
    pool = mp.Pool(processes=num_cpus)
    for data_idx, db_file, sql in zip(list(range(len(sqls))), db_files, sqls):
        pool.apply_async(execute_sql_wrapper, args=(data_idx, db_file, sql, timeout), callback=execute_callback_execute_sqls)
    pool.close()
    pool.join()

def mark_invalid_sqls(db_files, sqls, num_cpus=32, timeout=60):
    global execution_results
    execution_results = []
    execute_sqls_parallel(db_files, sqls, num_cpus=num_cpus, timeout=timeout)
    execution_results = sorted(execution_results, key=lambda x:x['data_idx'])

    for idx, res in enumerate(execution_results):
        if res["valid"] == 0:
            sqls[idx] = "Error SQL"
    return sqls

def major_voting(db_files, pred_sqls, sampling_num, return_random_one_when_all_errors=True, num_cpus=32, timeout=60):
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

def pass_at_k_evaluation(db_files, questions, per_question_pred_sqls, ground_truth_sqls, sampling_num, k, num_cpus=32, timeout=30):
    """
    True pass@k evaluation for BIRD: For each question, check if any of the top k predictions are correct.
    Uses parallel processing for better performance.
    Returns the pass@k accuracy directly.
    """
    global evaluation_results
    total_questions = len(questions)
    total_predictions = sum(len(preds) for preds in per_question_pred_sqls)
    total_evaluated_predictions = sum(min(len(preds), k) for preds in per_question_pred_sqls)

    print(f"Starting pass@{k} evaluation with {total_predictions} predictions across {total_questions} questions")
    print(f"Sampling num (cap per question): {sampling_num}, k: {k}, using {num_cpus} CPUs")

    # Prepare all evaluation tasks for parallel processing
    evaluation_tasks = []
    task_id = 0
    for question_idx, (db_file, question, preds, ground_truth) in enumerate(zip(db_files, questions, per_question_pred_sqls, ground_truth_sqls)):
        k_predictions = preds[:k]

        for pred_idx, pred_sql in enumerate(k_predictions):
            evaluation_tasks.append((task_id, db_file, question, ground_truth, pred_sql, question_idx, pred_idx))
            task_id += 1

    evaluation_results = []

    if evaluation_tasks:
        print(f"Executing {len(evaluation_tasks)} evaluation tasks in parallel (covering {total_evaluated_predictions} predictions)...")
        pool = mp.Pool(processes=num_cpus)

        def collect_result(result, question_idx, pred_idx):
            evaluation_results.append((*result, question_idx, pred_idx))

        for task in evaluation_tasks:
            task_id, db_file, question, ground_truth, pred_sql, question_idx, pred_idx = task
            pool.apply_async(
                compare_sql_wrapper,
                args=((task_id, db_file, question, ground_truth, pred_sql), timeout),
                callback=lambda result, qi=question_idx, pi=pred_idx: collect_result(result, qi, pi)
            )

        pool.close()
        pool.join()
    else:
        print("No predictions available for evaluation; marking all questions as failed for pass@k.")

    # Sort results by task_id to maintain order
    evaluation_results = sorted(evaluation_results, key=lambda x: x[0])
    print(f"Completed {len(evaluation_results)} evaluations")

    # Group results by question and compute pass@k
    pass_k_results = []
    correct_count = 0

    for question_idx in range(total_questions):
        # Get results for this question
        question_results = [
            result for result in evaluation_results
            if len(result) > 6 and result[6] == question_idx
        ]

        # Sort by pred_idx to get k predictions in order
        question_results = sorted(question_results, key=lambda x: x[7] if len(x) > 7 else 0)

        # Check if any prediction is correct
        question_passed = any(result[5] == 1 for result in question_results if len(result) > 5)
        valid_predictions = sum(1 for result in question_results if len(result) > 5 and result[5] == 1)

        if question_passed:
            correct_count += 1

        # Get the actual predictions for logging
        k_predictions = per_question_pred_sqls[question_idx][:k]

        pass_k_results.append({
            "question_idx": question_idx,
            "question": questions[question_idx],
            "passed": question_passed,
            "valid_predictions": valid_predictions,
            "total_k_predictions": len(k_predictions),
            "k_predictions": k_predictions
        })

    # Calculate pass@k accuracy
    pass_k_accuracy = correct_count / total_questions if total_questions > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"Pass@{k} Evaluation Results for BIRD:")
    print(f"Total questions: {total_questions}")
    print(f"Questions passed: {correct_count}")
    print(f"Pass@{k} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%)")
    print(f"{'='*60}\n")

    return pass_k_results, pass_k_accuracy

def save_error_details(evaluation_results, pred_file, mode_name, save_dir):
    """
    Save detailed error analysis files similar to Spider evaluation.

    Args:
        evaluation_results: List of evaluation results with 'correctness', 'question', 'pred_sql', 'ground_truth'
        pred_file: Path to prediction file
        mode_name: Name of the evaluation mode (e.g., 'greedy_search', 'major_voting', 'pass_at_k_1')
        save_dir: Directory to save error files
    """
    import pandas as pd

    # Create save directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Get file prefix from pred_file (e.g., 'birddev-dp-qwen3b_origin-generated_sql')
    file_prefix = os.path.basename(pred_file).rsplit('.', 1)[0]
    name = f"{file_prefix}_pred_{mode_name}_sqls"

    # Collect failed examples
    failed_indices = []
    failed_details = []

    for idx, res in enumerate(evaluation_results):
        if res["correctness"] == 0:
            failed_indices.append(idx)
            failed_details.append({
                'question_id': idx,
                'question': res.get("question", ""),
                'ground_truth_sql': res.get("ground_truth", ""),
                'predicted_sql': res.get("pred_sql", ""),
                'db_file': res.get("db_file", "")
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

def run_eval(gold_file, pred_file, db_path, mode, save_pred_sqls, save_dir="bird", num_cpus=32, timeout=60, sampling_num=None, k=None, limit=None):
    global evaluation_results
    gold_all = json.load(open(gold_file))
    pred_results = json.load(open(pred_file))
    pred_sql_key = "pred_sqls"
    # pred_sql_key = "responses"

    # Apply limit if specified
    if limit is not None and limit > 0:
        gold_all = gold_all[:limit]
        pred_results = pred_results[:limit]
        print(f"[INFO] Limited to first {limit} samples")

    # Handle partial datasets: match predictions to gold by db_id and question
    # Build a lookup from (db_id, question) -> gold entry
    if len(pred_results) != len(gold_all):
        print(f"[INFO] Pred file has {len(pred_results)} entries, gold file has {len(gold_all)} entries")
        print(f"[INFO] Matching predictions to gold entries by db_id and question...")

        gold_lookup = {}
        for g in gold_all:
            key = (g["db_id"], g["question"])
            gold_lookup[key] = g

        # Match each prediction to its gold entry
        gold = []
        matched_pred_results = []
        for pred in pred_results:
            key = (pred.get("db_id"), pred.get("question"))
            if key in gold_lookup:
                gold.append(gold_lookup[key])
                matched_pred_results.append(pred)
            else:
                print(f"[WARN] No gold match for: {key}")

        pred_results = matched_pred_results
        print(f"[INFO] Matched {len(gold)} entries for evaluation")
    else:
        gold = gold_all

    db_files = [os.path.join(db_path, data["db_id"], data["db_id"] + ".sqlite") for data in gold]
    questions = [data["question"] for data in gold]

    if "bird" in gold_file or 'BIRD' in gold_file:
        ground_truth_sqls = [data["SQL"] for data in gold]
    else:
        ground_truth_sqls = [data["query"] for data in gold]

    if mode == "greedy_search":
        pred_sqls = [res[pred_sql_key][0] for res in pred_results]

        # save the (greedy-search) predicted SQL so we can check it out later
        if save_pred_sqls:
            with open(pred_file[:-5] + "_pred_greedy_search_sqls.json", "w", encoding="utf-8") as f:
                f.write(json.dumps(pred_sqls, indent=2 ,ensure_ascii=False))
        
        assert len(pred_results) == len(pred_sqls) == len(db_files) == len(questions) == len(ground_truth_sqls)

        evaluation_results = []
        evaluate_sqls_parallel(db_files, questions, pred_sqls, ground_truth_sqls, num_cpus=num_cpus, timeout=timeout)

        # sort evaluation_results by question_id
        evaluation_results = sorted(evaluation_results, key=lambda x:x['question_id'])
        evaluation_scores = [res["correctness"] for res in evaluation_results]
        for res in evaluation_results:
            if res["correctness"] == 0:
                print("question:", res["question"])
                print("GT:", res["ground_truth"])
                print("Pred:", res["pred_sql"])
                print("-"*30)
        print("EX Accuracy (greedy search):", sum(evaluation_scores)/len(evaluation_scores))

        # Save error details
        save_error_details(evaluation_results, pred_file, "greedy_search", save_dir)

        return sum(evaluation_scores)/len(evaluation_scores), pred_sqls
    elif mode == "major_voting":
        total_sampling_num = len(pred_results[0][pred_sql_key])
        print(f"total_sampling_num: {total_sampling_num}")
        
        # Use specified sampling number or default to all samples
        if sampling_num is not None:
            sampling_num = min(sampling_num, total_sampling_num)
            print(f"Using sampling_num: {sampling_num} (specified: {sampling_num}, total available: {total_sampling_num})")
        else:
            sampling_num = total_sampling_num
            print(f"sampling_num: {sampling_num}")

        db_files = []
        for gold_data in gold:
            db_files.extend([os.path.join(db_path, gold_data["db_id"], gold_data["db_id"] + ".sqlite")] * sampling_num)

        pred_sqls = []
        for pred_data in pred_results:
            # Take only the first sampling_num predictions
            pred_sqls.extend(pred_data[pred_sql_key][:sampling_num])
        assert len(pred_sqls) == len(db_files)

        mj_pred_sqls = major_voting(db_files, pred_sqls, sampling_num, num_cpus=num_cpus, timeout=timeout)

        # save the (major-voting) predicted SQL so we can check it out later
        if save_pred_sqls:
            with open(pred_file[:-5] + "_pred_major_voting_sqls.json", "w", encoding="utf-8") as f:
                f.write(json.dumps(mj_pred_sqls, indent=2 ,ensure_ascii=False))

        # reset db_files
        db_files = []
        for gold_data in gold:
            db_files.append(os.path.join(db_path, gold_data["db_id"], gold_data["db_id"] + ".sqlite"))

        assert len(mj_pred_sqls) == len(db_files) == len(questions) == len(ground_truth_sqls)

        evaluation_results = []
        evaluate_sqls_parallel(db_files, questions, mj_pred_sqls, ground_truth_sqls, num_cpus=num_cpus, timeout=timeout)

        # sort evaluation_results by question_id
        evaluation_results = sorted(evaluation_results, key=lambda x:x['question_id'])
        evaluation_scores = [res["correctness"] for res in evaluation_results]
        print(f"EX Accuracy (major voting):\t {sum(evaluation_scores)/len(evaluation_scores) * 100:.2f}")

        # Save error details
        save_error_details(evaluation_results, pred_file, "major_voting", save_dir)

        # with open(pred_file[:-5] + '_errorcheck.txt', 'w') as f:
        #     f.write(str([res["correctness"] for res in evaluation_results]))

        return sum(evaluation_scores)/len(evaluation_scores), mj_pred_sqls
    elif mode == "pass_at_k":
        if k is None:
            raise ValueError("k must be specified for pass_at_k mode")

        total_sampling_num = len(pred_results[0][pred_sql_key])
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
            
        # Prepare per-question prediction lists (respecting sampling_num cap)
        per_question_pred_sqls = []
        for pred_data in pred_results:
            per_question_pred_sqls.append(pred_data[pred_sql_key][:sampling_num])

        assert len(per_question_pred_sqls) == len(db_files) == len(questions) == len(ground_truth_sqls)

        # Perform pass@k evaluation without assuming equal-length sampling across questions
        pass_k_results, pass_k_accuracy = pass_at_k_evaluation(
            db_files, questions, per_question_pred_sqls, ground_truth_sqls,
            sampling_num, k, num_cpus=num_cpus, timeout=timeout
        )

        # Save detailed results
        if save_pred_sqls:
            results_data = {
                "pass_at_k_accuracy": pass_k_accuracy,
                "k": k,
                "sampling_num": sampling_num,
                "total_questions": len(gold),
                "detailed_results": pass_k_results
            }
            with open(pred_file[:-5] + f"_pass_at_{k}_results.json", "w", encoding="utf-8") as f:
                f.write(json.dumps(results_data, indent=2, ensure_ascii=False))

        # Create summary file
        summary_file = pred_file.rsplit('.', 1)[0] + f"_pass_at_{k}_summary.txt"
        with open(summary_file, 'w') as f:
            f.write(f"Pass@{k} Evaluation Summary for BIRD\n")
            f.write(f"="*60 + "\n")
            f.write(f"Total questions: {len(gold)}\n")
            f.write(f"Questions passed: {sum(1 for r in pass_k_results if r['passed'])}\n")
            f.write(f"Pass@{k} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%)\n")
            f.write(f"Sampling number used: {sampling_num}\n")
            f.write(f"k value: {k}\n")

        print(f"Pass@{k} evaluation completed. Results saved to {summary_file}")

        # Return the accuracy and pass@k results
        return pass_k_accuracy, pass_k_results
    elif mode == "all_metrics":
        """
        All-in-one evaluation mode: runs greedy, major_voting, and pass@k for multiple k values.
        Supports variable number of candidates per question.
        """
        # Get per-question candidate counts (may vary)
        per_question_pred_sqls = []
        per_question_counts = []
        for pred_data in pred_results:
            sqls = pred_data[pred_sql_key]
            per_question_pred_sqls.append(sqls)
            per_question_counts.append(len(sqls))

        min_count = min(per_question_counts)
        max_count = max(per_question_counts)
        print(f"Candidates per question: min={min_count}, max={max_count}")

        # Use sampling_num to cap if specified
        if sampling_num is not None:
            per_question_pred_sqls = [sqls[:sampling_num] for sqls in per_question_pred_sqls]
            per_question_counts = [min(c, sampling_num) for c in per_question_counts]
            min_count = min(per_question_counts)
            max_count = max(per_question_counts)

        print(f"\n{'='*80}")
        print(f"Running ALL METRICS evaluation")
        print(f"This will compute: greedy, major_voting(4,8,16), pass@k(1,4,8,16)")
        print(f"{'='*80}\n")

        # Prepare data structures
        db_files_single = [os.path.join(db_path, data["db_id"], data["db_id"] + ".sqlite") for data in gold]

        # Flatten all predictions with variable lengths
        db_files_all = []
        pred_sqls_all = []
        question_boundaries = [0]  # Start indices for each question
        for q_idx, (gold_data, sqls) in enumerate(zip(gold, per_question_pred_sqls)):
            db_file = os.path.join(db_path, gold_data["db_id"], gold_data["db_id"] + ".sqlite")
            db_files_all.extend([db_file] * len(sqls))
            pred_sqls_all.extend(sqls)
            question_boundaries.append(question_boundaries[-1] + len(sqls))

        # Execute all pred SQLs once and cache results
        print(f"\n[1/3] Executing all {len(pred_sqls_all)} pred SQL queries in parallel...")
        global execution_results
        execution_results = []
        execute_sqls_parallel(db_files_all, pred_sqls_all, num_cpus=num_cpus, timeout=timeout)
        execution_results = sorted(execution_results, key=lambda x:x['data_idx'])
        print(f"Completed {len(execution_results)} pred SQL executions")

        # Organize pred execution results by question
        per_question_exec_results = []
        for q_idx in range(len(gold)):
            start = question_boundaries[q_idx]
            end = question_boundaries[q_idx + 1]
            per_question_exec_results.append(execution_results[start:end])

        # Execute gold SQLs once (for both major voting and pass@k)
        print("Executing gold SQLs...")
        execution_results = []
        execute_sqls_parallel(db_files_single, ground_truth_sqls, num_cpus=num_cpus, timeout=timeout)
        gold_exec_results = sorted(execution_results, key=lambda x:x['data_idx'])
        print(f"Completed {len(gold_exec_results)} gold SQL executions")

        # Build per-question correctness: compare each pred result with gold result
        # pred_sqls are already top-k valid, so per_question_counts IS the valid count
        per_question_correctness = []
        for q_idx in range(len(gold)):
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

        # 1. Greedy Search (first SQL of each question)
        print(f"\n[2/3] Computing Greedy Search accuracy...")
        greedy_correct = sum(1 for q_idx in range(len(gold)) if per_question_correctness[q_idx] and per_question_correctness[q_idx][0])
        greedy_accuracy = greedy_correct / len(gold)
        results_summary['greedy'] = greedy_accuracy
        print(f"✓ Greedy Search Accuracy: {greedy_accuracy:.4f} ({greedy_accuracy*100:.2f}%)")

        # Save greedy search error details
        greedy_evaluation_results = []
        for q_idx in range(len(gold)):
            greedy_evaluation_results.append({
                "question_id": q_idx,
                "question": questions[q_idx],
                "ground_truth": ground_truth_sqls[q_idx],
                "pred_sql": per_question_pred_sqls[q_idx][0] if per_question_pred_sqls[q_idx] else "",
                "db_file": db_files_single[q_idx],
                "correctness": 1 if (per_question_correctness[q_idx] and per_question_correctness[q_idx][0]) else 0
            })
        save_error_details(greedy_evaluation_results, pred_file, "greedy_search", save_dir)

        # 2. Major Voting for k=[4, 8, 16]
        # pred_sqls are already top-k valid candidates sorted by confidence
        print(f"\n[2/3] Computing Major Voting for k=4,8,16...")
        for k_val in [4, 8, 16]:
            mj_pred_exec_results = []  # Store the execution result of selected SQL
            n_capped = 0  # Count questions using fewer than k_val candidates

            for q_idx in range(len(gold)):
                actual_k = min(k_val, per_question_counts[q_idx])
                if actual_k < k_val:
                    n_capped += 1

                # Get top-k execution results
                exec_results = per_question_exec_results[q_idx][:actual_k]
                valid_results = [res for res in exec_results if res.get("valid", False)]

                if not valid_results:
                    # No valid results
                    mj_exec_result = None
                else:
                    # Perform major voting on valid results
                    major_voting_counting = dict()
                    for res in valid_results:
                        result_key = res.get("query_result")  # Use actual result for comparison
                        if result_key in major_voting_counting:
                            major_voting_counting[result_key]["votes"] += 1
                        else:
                            major_voting_counting[result_key] = {"votes": 1, "sql": res["sql"], "result": result_key}
                    major_vote = max(major_voting_counting.values(), key=lambda x: x["votes"])
                    mj_exec_result = major_vote["result"]

                mj_pred_exec_results.append(mj_exec_result)

            # Evaluate major voting results using cached gold results
            mj_evaluation_results = []
            correct_count = 0
            for q_idx in range(len(gold)):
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
                    "question": questions[q_idx],
                    "ground_truth": ground_truth_sqls[q_idx],
                    "pred_sql": per_question_pred_sqls[q_idx][0] if per_question_pred_sqls[q_idx] else "",
                    "db_file": db_files_single[q_idx],
                    "correctness": correctness
                })

            mv_accuracy = correct_count / len(gold)
            results_summary[f'major_voting_{k_val}'] = mv_accuracy
            if n_capped > 0:
                print(f"✓ Major Voting (k={k_val:2d}) Accuracy: {mv_accuracy:.4f} ({mv_accuracy*100:.2f}%) [{n_capped} questions used fewer valid samples]")
            else:
                print(f"✓ Major Voting (k={k_val:2d}) Accuracy: {mv_accuracy:.4f} ({mv_accuracy*100:.2f}%)")

            # Save major voting error details
            save_error_details(mj_evaluation_results, pred_file, f"major_voting_{k_val}", save_dir)

        # 3. Pass@k for k=[1, 4, 8, 16]
        # Using cached correctness computed above
        print(f"\n[3/3] Computing Pass@k for k=1,4,8,16...")

        for k_val in [1, 4, 8, 16]:
            n_capped = 0
            q_passed = {}

            for q_idx in range(len(gold)):
                actual_k = min(k_val, per_question_counts[q_idx])
                if actual_k < k_val:
                    n_capped += 1

                # Check if any of top-k predictions is correct
                k_correctness = per_question_correctness[q_idx][:actual_k]
                q_passed[q_idx] = any(k_correctness)

            passed_count = sum(q_passed.values())
            pass_k_accuracy = passed_count / len(gold)
            results_summary[f'pass_at_{k_val}'] = pass_k_accuracy
            if n_capped > 0:
                print(f"✓ Pass@{k_val:2d} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%) [{n_capped} questions used fewer samples]")
            else:
                print(f"✓ Pass@{k_val:2d} Accuracy: {pass_k_accuracy:.4f} ({pass_k_accuracy*100:.2f}%)")

            # Build pass_k_evaluation_results for error saving
            pass_k_evaluation_results = []
            for q_idx in range(len(gold)):
                pass_k_evaluation_results.append({
                    "question_id": q_idx,
                    "question": questions[q_idx],
                    "ground_truth": ground_truth_sqls[q_idx],
                    "pred_sql": per_question_pred_sqls[q_idx][0] if per_question_pred_sqls[q_idx] else "",
                    "db_file": db_files_single[q_idx],
                    "correctness": 1 if q_passed[q_idx] else 0
                })

            # Save pass@k error details
            save_error_details(pass_k_evaluation_results, pred_file, f"pass_at_{k_val}", save_dir)

        # Build list of questions with less than K candidates for each K (for info)
        less_than_k_info = {}
        for k_val in [4, 8, 16]:
            less_than_k = [(i, per_question_counts[i]) for i in range(len(gold)) if per_question_counts[i] < k_val]
            less_than_k_info[k_val] = len(less_than_k)

        # Print final summary
        print(f"\n{'='*80}")
        print(f"FINAL RESULTS SUMMARY (candidates: min={min_count}, max={max_count})")
        print(f"{'='*80}")
        print(f"Greedy Search:        {results_summary['greedy']:.4f} ({results_summary['greedy']*100:.2f}%)")
        print(f"-"*80)
        for k_val in [4, 8, 16]:
            if f'major_voting_{k_val}' in results_summary:
                acc = results_summary[f'major_voting_{k_val}']
                n_capped = less_than_k_info[k_val]
                if n_capped > 0:
                    print(f"Major Voting (k={k_val:2d}):  {acc:.4f} ({acc*100:.2f}%) [{n_capped} questions used fewer samples]")
                else:
                    print(f"Major Voting (k={k_val:2d}):  {acc:.4f} ({acc*100:.2f}%)")
        print(f"-"*80)
        for k_val in [1, 4, 8, 16]:
            if f'pass_at_{k_val}' in results_summary:
                acc = results_summary[f'pass_at_{k_val}']
                n_capped = less_than_k_info.get(k_val, 0)
                if n_capped > 0:
                    print(f"Pass@{k_val:2d}:              {acc:.4f} ({acc*100:.2f}%) [{n_capped} questions used fewer samples]")
                else:
                    print(f"Pass@{k_val:2d}:              {acc:.4f} ({acc*100:.2f}%)")
        print(f"{'='*80}\n")

        # Save summary to file
        summary_file = pred_file.rsplit('.', 1)[0] + "_all_metrics_summary.txt"
        with open(summary_file, 'w') as f:
            f.write(f"ALL METRICS EVALUATION SUMMARY\n")
            f.write(f"{'='*80}\n")
            f.write(f"Candidates per question: min={min_count}, max={max_count}\n")
            f.write(f"Total questions: {len(gold)}\n")
            f.write(f"{'='*80}\n\n")
            f.write(f"Greedy Search:        {results_summary['greedy']:.4f} ({results_summary['greedy']*100:.2f}%)\n")
            f.write(f"\nMajor Voting:\n")
            for k_val in [4, 8, 16]:
                if f'major_voting_{k_val}' in results_summary:
                    acc = results_summary[f'major_voting_{k_val}']
                    n_capped = less_than_k_info[k_val]
                    if n_capped > 0:
                        f.write(f"  k={k_val:2d}:  {acc:.4f} ({acc*100:.2f}%) [{n_capped} questions used fewer samples]\n")
                    else:
                        f.write(f"  k={k_val:2d}:  {acc:.4f} ({acc*100:.2f}%)\n")
            f.write(f"\nPass@k:\n")
            for k_val in [1, 4, 8, 16]:
                if f'pass_at_{k_val}' in results_summary:
                    acc = results_summary[f'pass_at_{k_val}']
                    n_capped = less_than_k_info.get(k_val, 0)
                    if n_capped > 0:
                        f.write(f"  k={k_val:2d}:  {acc:.4f} ({acc*100:.2f}%) [{n_capped} questions used fewer samples]\n")
                    else:
                        f.write(f"  k={k_val:2d}:  {acc:.4f} ({acc*100:.2f}%)\n")

            # Add detailed list of questions with less than K candidates
            f.write(f"\n{'='*80}\n")
            f.write(f"Questions with less than K candidates:\n")
            f.write(f"{'='*80}\n")
            for k_val in [4, 8, 16]:
                less_than = [(i, per_question_counts[i]) for i in range(len(gold)) if per_question_counts[i] < k_val]
                if less_than:
                    f.write(f"\nLess than {k_val} candidates ({len(less_than)} questions):\n")
                    for q_idx, count in less_than:
                        db_id = gold[q_idx].get('db_id', 'unknown')
                        f.write(f"  [{q_idx}] {db_id}: {count} candidates\n")
                else:
                    f.write(f"\nLess than {k_val} candidates: None\n")

        print(f"Summary saved to: {summary_file}\n")

        return results_summary, None

def main():
    opt = parse_option()
    print(f"Starting evaluation...")
    print(f"Gold file: {opt.gold}")
    print(f"Pred file: {opt.pred}")
    print(f"DB path: {opt.db_path}")
    print(f"Mode: {opt.mode}")
    print(f"Sampling num: {opt.sampling_num}")
    print(f"k: {opt.k}")
    print(f"Save dir: {opt.save_dir}")
    print(f"Limit: {opt.limit}")

    # Flush output immediately for logging
    sys.stdout.flush()

    run_eval(opt.gold, opt.pred, opt.db_path, opt.mode, False, save_dir=opt.save_dir, num_cpus=32, timeout=60, sampling_num=opt.sampling_num, k=opt.k, limit=opt.limit)


if __name__ == "__main__":
    main()