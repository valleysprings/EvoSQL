"""
Execution logger for TTS² SQL execution results.

Handles logging SQL execution results and scoring phases.
Also includes export_results for final result export.
"""

import json
import os
from typing import List, Dict, Any, Optional
from datetime import datetime

from utils.parser.llm import extract_sql_from_response
from memory.pool import Pool


class ExecutionLogger:
    """Unified logger for execution + scoring phases."""

    def __init__(self, log_dir: str, enabled: bool = False, model_tag: str = "model"):
        self.enabled = enabled
        self.log_dir = log_dir
        self.model_tag = model_tag
        self.log_file = None
        self.call_count = 0
        self.total_executions = 0
        self.success_count = 0
        self.error_count = 0
        self.timeout_count = 0
        self.empty_count = 0
        self.total_scored = 0

        if enabled and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log_file = os.path.join(log_dir, f'{model_tag}_exec.jsonl')

    def reset(self, suffix: str = ""):
        self.call_count = 0
        self.total_executions = 0
        self.success_count = 0
        self.error_count = 0
        self.timeout_count = 0
        self.empty_count = 0
        self.total_scored = 0
        if self.enabled and self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            self.log_file = os.path.join(self.log_dir, f'{self.model_tag}{suffix}_exec.jsonl')

    def log_execution(self, problem_idx: int, sql: str, exec_info: Dict, db_path: str = "",
                      db_id: str = "", iteration: int = 0, source: str = "unknown"):
        if not self.enabled or not self.log_file:
            return

        self.total_executions += 1

        if exec_info.get('timeout', False):
            self.timeout_count += 1
            status = 'timeout'
        elif not exec_info.get('syntax_valid', True):
            self.error_count += 1
            status = 'syntax_error'
        elif exec_info.get('execution_error'):
            self.error_count += 1
            status = 'runtime_error'
        elif not exec_info.get('has_result', True):
            self.empty_count += 1
            status = 'empty_result'
        else:
            self.success_count += 1
            status = 'success'

        # Only log first 3 rows of result to save space
        result = exec_info.get('result')
        if result and isinstance(result, list) and len(result) > 3:
            result = result[:3]

        entry = {
            'phase': 'execution', 'execution_id': self.total_executions, 'problem_idx': problem_idx,
            'iteration': iteration, 'source': source, 'timestamp': datetime.now().isoformat(),
            'db_id': db_id, 'sql': sql, 'status': status, 'syntax_valid': exec_info.get('syntax_valid', False),
            'has_result': exec_info.get('has_result', False), 'timeout': exec_info.get('timeout', False),
            'row_count': exec_info.get('num_rows', exec_info.get('row_count', 0)),
            'execution_time': exec_info.get('execution_time', 0),
            'error_message': str(exec_info.get('error_message', exec_info.get('error_msg', ''))) if exec_info.get('error_message') or exec_info.get('error_msg') else '',
            'result': result,
        }
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def log_scores(self, problem_idx: int, candidates: List, iteration: int = 0,
                   phase: str = "scoring", db_id: str = "", question: str = ""):
        if not self.enabled or not self.log_file:
            return

        self.call_count += 1

        for cand_idx, cand in enumerate(candidates):
            scores = cand.verifier_scores or {}
            entry = {
                'phase': 'scoring', 'call_id': self.call_count, 'problem_idx': problem_idx,
                'cand_idx': cand_idx, 'iteration': iteration, 'scoring_phase': phase,
                'timestamp': datetime.now().isoformat(), 'db_id': db_id, 'question': question,
                'sql': cand.sql, 'confidence': cand.confidence, 'utility': getattr(cand, 'utility', 0.0),
                'selection_count': getattr(cand, 'selection_count', 0),
                'consistency_bonus': getattr(cand, 'consistency_bonus', 0.0),
                'score_fields': list(scores.keys()),
                'scores': scores,
                'score': scores.get('score'),
                'alignment_score': scores.get('alignment'), 'schema_score': scores.get('schema'),
                'logic_score': scores.get('logic'), 'completeness_score': scores.get('completeness'),
                'next_target': cand.next_target or '', 'issues': cand.issues or '',
                'reasoning': cand.reasoning or '', 'raw_response': cand.verifier_raw_response or '',
            }
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            self.total_scored += 1

    def log_scoring_stats(self, problems: List[Dict], unscored_lists: List[List], logger):
        exec_error_count = empty_result_count = timeout_count = 0

        for problem in problems:
            pool = problem.pool if hasattr(problem, 'pool') else None
            if not pool:
                continue
            for cand in pool.get_invalid():
                exec_info = cand.exec_info
                if exec_info.get('timeout', False):
                    timeout_count += 1
                elif exec_info.get('syntax_valid', False) and not exec_info.get('has_result', False):
                    empty_result_count += 1
                else:
                    exec_error_count += 1

        scores = []
        parse_failed_count = 0

        for scored_list in unscored_lists:
            for cand in scored_list:
                parsed_ok = bool(cand.verifier_scores)
                if not parsed_ok and (cand.issues or '') == 'Parse failed':
                    parse_failed_count += 1
                if parsed_ok:
                    scores.append(cand.confidence)

        logger.detail(f"Errors (conf=0):  EXEC_ERROR:{exec_error_count}, EMPTY_RESULT:{empty_result_count}, TIMEOUT:{timeout_count}, PARSE_FAILED:{parse_failed_count}")

        if scores:
            avg_conf = sum(scores) / len(scores)
            high_conf = sum(1 for s in scores if s >= 8)
            low_conf = sum(1 for s in scores if s < 5)
            logger.detail(f"Confidence stats: avg={avg_conf:.1f}, high(>=8):{high_conf}, low(<5):{low_conf}")

    def log_summary(self):
        if self.enabled and self.log_file:
            print(f"[Debug] Critic log: {self.log_file}")
            print(f"        Executions: {self.total_executions} (ok:{self.success_count} err:{self.error_count} timeout:{self.timeout_count} empty:{self.empty_count})")
            print(f"        Scored: {self.total_scored} candidates")

    def get_stats(self) -> Dict[str, Any]:
        return {
            'call_count': self.call_count, 'total_executions': self.total_executions,
            'success_count': self.success_count, 'error_count': self.error_count,
            'timeout_count': self.timeout_count, 'empty_count': self.empty_count,
            'total_scored': self.total_scored, 'log_file': self.log_file,
        }

    def get_success_rate(self) -> float:
        return self.success_count / self.total_executions if self.total_executions > 0 else 0.0

    def export_candidates_for_iteration(self, problems: List, iteration: int, M: int = None):
        """Export candidates created in this iteration to jsonl."""
        if not self.enabled or not self.log_dir:
            return

        # Create candidate directory
        candidate_dir = os.path.join(os.path.dirname(self.log_dir), 'candidate')
        os.makedirs(candidate_dir, exist_ok=True)

        m_prefix = f'M{M}_' if M is not None else ''
        jsonl_file = os.path.join(candidate_dir, f'{self.model_tag}_{m_prefix}round{iteration}_candidates.jsonl')

        with open(jsonl_file, 'w', encoding='utf-8') as f:
            for prob_idx, problem in enumerate(problems):
                pool = problem.pool if hasattr(problem, 'pool') else None
                if not pool:
                    continue
                problem_meta = getattr(pool, 'problem_meta', {}) or {}
                problem_log_idx = problem_meta.get(
                    'global_problem_idx',
                    getattr(problem, 'global_problem_idx', prob_idx),
                )
                try:
                    problem_log_idx = int(problem_log_idx)
                except (TypeError, ValueError):
                    problem_log_idx = prob_idx

                # Export candidates created in this iteration
                for cand_idx, cand in enumerate(pool.candidates):
                    if cand.created_iter == iteration:
                        entry = cand.to_dict()
                        entry['problem_idx'] = problem_log_idx
                        entry['local_problem_idx'] = prob_idx
                        entry['cand_idx'] = cand_idx
                        entry['db_id'] = problem.db_id
                        entry['question'] = problem.question
                        f.write(json.dumps(entry, ensure_ascii=False, default=str) + '\n')


def export_results(
    problems: List[Dict],
    output_file: str,
    data_source: str = 'spider',
    method_tag: str = 'co-evolve',
    limit_prefix: str = '',
    dataset: str = 'spider',
    model_tag: str = 'model',
    debug: bool = False,
    m_suffix: str = '',
    log_suffix: str = '',
):
    """
    Export results to JSON format.

    Args:
        problems: List of problems with candidates
        output_file: Output file path
        data_source: Dataset name
        method_tag: Method tag (e.g., 'co-evolve', 'self-evolve', 'single_turn')
        limit_prefix: Limit prefix for logging path
        dataset: Dataset name for logging path
        model_tag: Model tag for logging path
    """
    # Create debug log file in logs/ directory
    # Path structure:
    #   Single mode: logs/single_turn/{limit_prefix}/{dataset}/candidate/{model_tag}_candidates_debug.log
    #   Multi-turn mode: logs/multi_turn/{limit_prefix}/{method_tag}/{dataset}/candidate/{model_tag}_candidates_debug.log
    if method_tag == "single_turn":
        log_dir = os.path.join('logs', 'single_turn', limit_prefix, dataset)
    else:
        # Multi-turn mode (co-evolve, self-evolve, etc.)
        log_dir = os.path.join('logs', 'multi_turn', limit_prefix, method_tag, dataset)
    if log_suffix:
        log_dir = os.path.join(log_dir, log_suffix)

    candidate_dir = os.path.join(log_dir, 'candidate')
    os.makedirs(candidate_dir, exist_ok=True)
    debug_log_file = os.path.join(candidate_dir, f'{model_tag}{m_suffix}_candidates_debug.log')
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
        jsonl_file = os.path.join(candidate_dir, f'{model_tag}_candidates.jsonl')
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
