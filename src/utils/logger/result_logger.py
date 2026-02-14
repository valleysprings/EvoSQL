"""
Result export logger for TTS² evolution results.

Handles exporting final results to JSON and creating debug logs.
"""

import json
import os
from typing import List, Dict, Any

from utils.parser.llm import extract_sql_from_response
from memory.pool import Pool


def export_results(
    problems: List[Dict],
    output_file: str,
    data_source: str = 'spider',
    method_tag: str = 'lineage',
    limit_prefix: str = '',
    dataset: str = 'spider',
    variant: str = 'origin',
    model_tag: str = 'model',
    debug: bool = False,
    m_suffix: str = '',
):
    """
    Export results to JSON format.

    Args:
        problems: List of problems with candidates
        output_file: Output file path
        data_source: Dataset name
        method_tag: Method tag (e.g., 'lineage', 'iteration', 'single_turn')
        limit_prefix: Limit prefix for logging path
        dataset: Dataset name for logging path
        variant: Variant name for logging path
        model_tag: Model tag for logging path
    """
    # Create debug log file in logs/ directory
    # Path structure:
    #   Single mode: logs/single_turn/{limit_prefix}/{dataset}/{variant}/{model_tag}_candidates_debug.log
    #   Multi-turn mode: logs/multi_turn/{limit_prefix}/{method_tag}/{dataset}/{variant}/{model_tag}_candidates_debug.log
    if method_tag == "single_turn":
        log_dir = os.path.join('logs', 'single_turn', limit_prefix, dataset, variant)
    else:
        # Multi-turn mode (lineage, iteration, etc.)
        log_dir = os.path.join('logs', 'multi_turn', limit_prefix, method_tag, dataset, variant)
    os.makedirs(log_dir, exist_ok=True)
    debug_log_file = os.path.join(log_dir, f'{model_tag}{m_suffix}_candidates_debug.log')
    debug_log = open(debug_log_file, 'w', encoding='utf-8')
    debug_log.write("="*80 + "\n")
    debug_log.write("CANDIDATES DEBUG LOG\n")
    debug_log.write("="*80 + "\n\n")

    results = []
    for prob_idx, problem in enumerate(problems):
        db_id = problem.db_id
        question = problem.question

        # Get final candidates
        final_candidates = Pool.get_final_candidates(problem)

        # Sort candidates by confidence score (high to low)
        sorted_candidates = sorted(
            final_candidates,
            key=lambda c: c.confidence,
            reverse=True
        )

        # Debug logging: Write all candidates for this problem
        debug_log.write(f"\n{'='*80}\n")
        debug_log.write(f"Problem {prob_idx} (db_id: {db_id})\n")
        debug_log.write(f"{'='*80}\n")
        debug_log.write(f"Question: {question}\n\n")

        # Expand candidates by count and prepare for output
        expanded_candidates = []
        extracted_sqls = []
        exec_infos = []

        for cand in sorted_candidates:
            try:
                text = cand.raw_response or cand.sql
                exec_info = cand.exec_info
                confidence = cand.confidence

                sql = extract_sql_from_response(text)

                expanded_candidates.append({
                    'sql': sql,
                    'confidence': confidence,
                    'exec_info': exec_info,
                    'cand': cand
                })
                extracted_sqls.append(sql)
                exec_infos.append(exec_info)
            except Exception as e:
                print(f"Warning: Failed to extract SQL: {e}")
                extracted_sqls.append("")
                exec_infos.append({})

        # Debug logging: Write expanded candidates (sorted by score)
        debug_log.write(f"Total candidates (after expansion): {len(expanded_candidates)}\n\n")

        for idx, exp_cand in enumerate(expanded_candidates):
            cand = exp_cand['cand']
            sql = exp_cand['sql']
            confidence = exp_cand['confidence']
            exec_info = exp_cand['exec_info']

            debug_log.write(f"Candidate {idx} (Score: {confidence:.4f}):\n")
            debug_log.write(f"  SQL: {sql}\n")

            debug_log.write(f"  Valid: {cand.valid}\n")
            debug_log.write(f"  Syntax Valid: {cand.syntax_only_valid}\n")
            if exec_info:
                debug_log.write(f"  Exec Info:\n")
                debug_log.write(f"    - syntax_valid: {exec_info.get('syntax_valid', False)}\n")
                debug_log.write(f"    - has_result: {exec_info.get('has_result', False)}\n")
                if exec_info.get('error'):
                    debug_log.write(f"    - error: {exec_info.get('error')[:100]}\n")
                if exec_info.get('result_hash'):
                    debug_log.write(f"    - result_hash: {exec_info.get('result_hash')}\n")
            if cand.source:
                debug_log.write(f"  Source: {cand.source}\n")
            debug_log.write("\n")

        # Use first valid SQL as the main query
        query = next((sql for sql in extracted_sqls if sql), "")

        # Debug logging: Summary for this problem
        debug_log.write(f"Total candidates after expansion: {len(extracted_sqls)}\n")
        debug_log.write(f"First valid SQL (used as query): {query[:200] if query else 'NONE'}{'...' if query and len(query) > 200 else ''}\n")

        result_entry = {
            "db_id": db_id,
            "query": query,
            "question": question,
            "pred_sqls": extracted_sqls,
            "exec_infos": exec_infos,
        }

        if problem.gold_sql:
            result_entry['gold_sql'] = problem.gold_sql

        results.append(result_entry)

    # Close debug log
    debug_log.write(f"\n{'='*80}\n")
    debug_log.write(f"EXPORT COMPLETE: {len(results)} problems processed\n")
    debug_log.write(f"{'='*80}\n")
    debug_log.close()

    # ===== Candidate JSONL (all metadata, debug only) =====
    if debug:
        jsonl_file = os.path.join(log_dir, f'{model_tag}{m_suffix}_candidates.jsonl')
        with open(jsonl_file, 'w', encoding='utf-8') as jf:
            for prob_idx, problem in enumerate(problems):
                pool = problem.pool
                if pool is None:
                    continue
                db_id = problem.db_id
                question = problem.question
                for cand_idx, cand in enumerate(pool.candidates):
                    entry = cand.to_dict()
                    entry['problem_idx'] = prob_idx
                    entry['cand_idx'] = cand_idx
                    entry['db_id'] = db_id
                    entry['question'] = question
                    entry['early_stopped'] = pool.early_stopped
                    entry['early_stop_iter'] = pool.early_stop_iter
                    jf.write(json.dumps(entry, ensure_ascii=False, default=str) + '\n')
        print(f"Candidate JSONL saved to: {jsonl_file}")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(results)} results to: {output_file}")
    print(f"Debug log saved to: {debug_log_file}")
