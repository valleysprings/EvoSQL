"""
Self-Evolve V3: Skeleton-Constrained Mutation with Confidence Verifier

Key improvements over previous versions:
1. Round 0: Elicit with decomposition, extract skeleton from consensus
2. Router: Detect easy vs hard tasks based on consistency
3. Controlled mutation: Each version mutates DIFFERENT parts (not random)
4. Verifier: LLM confidence scoring without gold answer leakage
5. Skeleton constraint: Mutations must preserve skeleton structure

Flow:
- Round 0: Generate K candidates (elicit) -> Extract skeleton from consensus
- Router: Check consistency -> Easy tasks go to simple RSA + majority voting
- Round 1+: Generate mutations on fixed skeleton (controlled parts)
          -> Verify with LLM (syntax + confidence)
          -> Select top candidates
- Final: Majority voting

Usage:
    from self_aggregation_v3 import skeleton_constrained_evolve_loop
"""

import sys
import os
import sqlite3
import re
import random
import numpy as np
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from func_timeout import func_timeout, FunctionTimedOut

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# Add src to path for prompt import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import create_llm
from prompt.evolve_v3 import (
    build_elicit_prompt_v3,
    build_mutation_prompt_v3,
    build_verifier_prompt_v3,
    parse_verifier_response,
    MUTATION_INSTRUCTIONS,
)


# ==============================================================================
# SQL Execution Utilities
# ==============================================================================

def extract_sql_from_response(response: str) -> str:
    """Extract SQL query from model response."""
    # Try to find SQL in code block
    pattern = r"```sql\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Try to find SQL in answer tags
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\s*```", "", sql)
        return sql.strip()

    # Fallback: try to find SELECT statement
    pattern = r"(SELECT\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    return response.strip()


def execute_sql_check(db_path: str, sql: str, timeout: float = 30.0) -> Dict[str, Any]:
    """Execute SQL and check syntax + result."""
    result = {
        'sql': sql,
        'syntax_valid': False,
        'has_result': False,
        'num_rows': 0,
        'result_hash': None,
        'error_msg': None,
        'timeout': False,
    }

    if not sql or not sql.strip():
        result['error_msg'] = 'Empty SQL'
        return result

    def _execute():
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        try:
            cursor.execute(sql)
            rows = cursor.fetchall()
            return rows
        finally:
            conn.close()

    try:
        rows = func_timeout(timeout, _execute)
        result['syntax_valid'] = True
        result['has_result'] = len(rows) > 0
        result['num_rows'] = len(rows)
        # Create hash for consistency check
        result['result_hash'] = hash(str(sorted(rows))) if rows else 0
    except FunctionTimedOut:
        result['timeout'] = True
        result['error_msg'] = 'Execution timeout'
    except Exception as e:
        result['error_msg'] = str(e)

    return result


def get_exec_status_string(exec_info: Dict) -> str:
    """Convert execution info to human-readable string."""
    if exec_info.get('timeout'):
        return "TIMEOUT"
    elif not exec_info.get('syntax_valid'):
        return f"SYNTAX ERROR: {exec_info.get('error_msg', 'unknown')[:50]}"
    elif exec_info.get('has_result'):
        return f"OK, {exec_info.get('num_rows', '?')} rows returned"
    else:
        return "OK, empty result"


# ==============================================================================
# Skeleton Extraction
# ==============================================================================

def extract_skeleton_from_sql(sql: str) -> str:
    """
    Extract structural skeleton from SQL.
    Keeps clause structure, replaces specific values with placeholders.
    """
    if not sql:
        return ""

    sql_upper = sql.strip().upper()
    skeleton_parts = []

    # Detect subquery
    has_subquery = 'SELECT' in sql_upper[sql_upper.find('FROM'):] if 'FROM' in sql_upper else False

    # SELECT clause
    if 'SELECT' in sql_upper:
        if 'DISTINCT' in sql_upper[:sql_upper.find('FROM')] if 'FROM' in sql_upper else 'DISTINCT' in sql_upper:
            skeleton_parts.append("SELECT DISTINCT [COLUMNS]")
        elif re.search(r'(COUNT|SUM|AVG|MAX|MIN)\s*\(', sql_upper):
            skeleton_parts.append("SELECT [AGGREGATION]")
        else:
            skeleton_parts.append("SELECT [COLUMNS]")

    # FROM clause
    if 'FROM' in sql_upper:
        skeleton_parts.append("FROM [TABLES]")

    # JOIN clauses
    if 'LEFT JOIN' in sql_upper:
        skeleton_parts.append("LEFT JOIN [TABLE] ON [CONDITION]")
    elif 'RIGHT JOIN' in sql_upper:
        skeleton_parts.append("RIGHT JOIN [TABLE] ON [CONDITION]")
    elif 'INNER JOIN' in sql_upper or 'JOIN' in sql_upper:
        skeleton_parts.append("JOIN [TABLE] ON [CONDITION]")

    # WHERE clause
    if 'WHERE' in sql_upper:
        if has_subquery:
            skeleton_parts.append("WHERE [CONDITIONS WITH SUBQUERY]")
        else:
            skeleton_parts.append("WHERE [CONDITIONS]")

    # GROUP BY
    if 'GROUP BY' in sql_upper:
        skeleton_parts.append("GROUP BY [COLUMNS]")

    # HAVING
    if 'HAVING' in sql_upper:
        skeleton_parts.append("HAVING [CONDITION]")

    # ORDER BY
    if 'ORDER BY' in sql_upper:
        skeleton_parts.append("ORDER BY [COLUMNS]")

    # LIMIT
    if 'LIMIT' in sql_upper:
        skeleton_parts.append("LIMIT [N]")

    return " ".join(skeleton_parts) if skeleton_parts else "SELECT [COLUMNS] FROM [TABLE]"


def get_skeleton_signature(skeleton: str) -> str:
    """Get a normalized signature for skeleton comparison."""
    # Remove placeholders, keep structure keywords
    keywords = ['SELECT', 'DISTINCT', 'AGGREGATION', 'FROM', 'JOIN', 'LEFT', 'RIGHT',
                'INNER', 'WHERE', 'SUBQUERY', 'GROUP', 'BY', 'HAVING', 'ORDER', 'LIMIT']
    signature = []
    for word in skeleton.upper().split():
        if word.strip('[]') in keywords or word in keywords:
            signature.append(word.strip('[]'))
    return '_'.join(signature)


# ==============================================================================
# Consistency Detection & Routing
# ==============================================================================

def check_consistency(candidates: List[Dict], threshold: float = 0.6) -> Tuple[bool, str, Dict]:
    """
    Check if candidates are consistent enough to skip mutation.

    Args:
        candidates: List of dicts with 'sql', 'exec_info', 'skeleton'
        threshold: Consistency threshold (0-1)

    Returns:
        (is_consistent, majority_skeleton, stats)
    """
    # Only consider valid candidates
    valid_cands = [c for c in candidates if c.get('exec_info', {}).get('syntax_valid', False)]

    if not valid_cands:
        return False, "", {"valid_ratio": 0, "skeleton_consistency": 0, "result_consistency": 0}

    valid_ratio = len(valid_cands) / len(candidates)

    # Check skeleton consistency
    skeletons = [c.get('skeleton', '') for c in valid_cands]
    skeleton_counter = Counter(skeletons)
    majority_skeleton, majority_count = skeleton_counter.most_common(1)[0]
    skeleton_consistency = majority_count / len(valid_cands)

    # Check result consistency (for candidates with results)
    result_cands = [c for c in valid_cands if c.get('exec_info', {}).get('has_result', False)]
    if result_cands:
        result_hashes = [c.get('exec_info', {}).get('result_hash', 0) for c in result_cands]
        result_counter = Counter(result_hashes)
        _, result_majority_count = result_counter.most_common(1)[0]
        result_consistency = result_majority_count / len(result_cands)
    else:
        result_consistency = 0

    stats = {
        "valid_ratio": valid_ratio,
        "skeleton_consistency": skeleton_consistency,
        "result_consistency": result_consistency,
        "n_valid": len(valid_cands),
        "n_total": len(candidates),
    }

    # Consider consistent if:
    # 1. High valid ratio AND
    # 2. High skeleton consistency OR high result consistency
    is_consistent = (
        valid_ratio >= 0.7 and
        (skeleton_consistency >= threshold or result_consistency >= threshold)
    )

    return is_consistent, majority_skeleton, stats


# ==============================================================================
# Selection Strategy
# ==============================================================================

def select_top_candidates_v3(
    candidates: List[Dict],
    M: int,
    strategy: str = 'confidence'
) -> List[Dict]:
    """
    Select top M candidates based on confidence scores.

    Strategies:
        - 'confidence': Sort by confidence score
        - 'diverse': Mix of high confidence and diverse skeletons
        - 'execution': Prioritize execution success
    """
    if len(candidates) <= M:
        return candidates

    if strategy == 'confidence':
        # Sort by confidence score (higher is better)
        sorted_cands = sorted(
            candidates,
            key=lambda x: x.get('confidence', 0),
            reverse=True
        )
        return sorted_cands[:M]

    elif strategy == 'execution':
        # Sort by execution success, then confidence
        def sort_key(c):
            exec_info = c.get('exec_info', {})
            if exec_info.get('has_result'):
                return (3, c.get('confidence', 0))
            elif exec_info.get('syntax_valid'):
                return (2, c.get('confidence', 0))
            elif exec_info.get('timeout'):
                return (1, c.get('confidence', 0))
            else:
                return (0, c.get('confidence', 0))

        sorted_cands = sorted(candidates, key=sort_key, reverse=True)
        return sorted_cands[:M]

    elif strategy == 'diverse':
        # Take top candidates but ensure skeleton diversity
        sorted_cands = sorted(
            candidates,
            key=lambda x: x.get('confidence', 0),
            reverse=True
        )

        selected = []
        seen_skeletons = set()

        # First pass: one per skeleton
        for c in sorted_cands:
            skel = c.get('skeleton', '')
            if skel not in seen_skeletons and len(selected) < M:
                selected.append(c)
                seen_skeletons.add(skel)

        # Second pass: fill remaining with top confidence
        for c in sorted_cands:
            if c not in selected and len(selected) < M:
                selected.append(c)

        return selected[:M]

    else:
        return candidates[:M]


# ==============================================================================
# Core Iteration Logic
# ==============================================================================

def run_round_0_elicit(
    llm: LLM,
    tokenizer: AutoTokenizer,
    problems: List[Dict],
    K: int,
    temperature: float,
    max_tokens: int,
    exec_timeout: float = 30.0,
) -> List[Dict]:
    """
    Round 0: Generate initial candidates with elicit prompt.
    Extract skeleton from majority consensus.
    """
    requests = []

    for problem in problems:
        question = problem['orig_prompt']
        prompt = build_elicit_prompt_v3(question)
        chat_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True
        )
        requests.append(chat_prompt)

    print(f"\n=== Round 0: Elicit (generating {K} candidates) ===")
    print(f"First prompt example:\n{requests[0][:1500]}...")
    print("=" * 50)

    sampling_params = SamplingParams(
        n=K,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    outputs = llm.generate(requests, sampling_params)

    # Process results
    for problem, output in tqdm(zip(problems, outputs), desc="Processing Round 0", total=len(problems)):
        responses = [o.text for o in output.outputs]
        db_path = problem.get('db_path')

        candidates = []
        for resp in responses:
            sql = extract_sql_from_response(resp)
            skeleton = extract_skeleton_from_sql(sql)

            exec_info = {}
            if db_path and os.path.exists(db_path):
                exec_info = execute_sql_check(db_path, sql, exec_timeout)

            candidates.append({
                'sql': sql,
                'raw_response': resp,
                'skeleton': skeleton,
                'exec_info': exec_info,
            })

        # Check consistency and extract majority skeleton
        is_consistent, majority_skeleton, consistency_stats = check_consistency(candidates)

        problem['round_0_candidates'] = candidates
        problem['is_consistent'] = is_consistent
        problem['consistency_stats'] = consistency_stats
        problem['skeleton'] = majority_skeleton if majority_skeleton else extract_skeleton_from_sql(candidates[0]['sql'])
        problem['candidates'] = [c['raw_response'] for c in candidates]

        if is_consistent:
            print(f"  [CONSISTENT] Skeleton: {majority_skeleton[:50]}...")
        else:
            print(f"  [NEEDS MUTATION] Stats: {consistency_stats}")

    return problems


def run_mutation_round(
    llm: LLM,
    tokenizer: AutoTokenizer,
    problems: List[Dict],
    K: int,
    M: int,
    temperature: float,
    max_tokens: int,
    iteration: int,
    exec_timeout: float = 30.0,
    use_verifier: bool = True,
) -> List[Dict]:
    """
    Mutation round: Generate controlled mutations on skeleton.

    Key insight from pipeline diagram:
    - Each of the M selected candidates is EXPANDED to K/M variants
    - This keeps the total population at K candidates per round
    - Final K candidates are used for majority voting
    """
    # Define mutation schedule - each candidate gets a different target
    mutation_targets = ["SELECT", "FROM_JOIN", "WHERE", "GROUP_ORDER"]

    # Calculate how many variants each selected candidate should produce
    variants_per_candidate = K // M
    extra_variants = K % M  # Distribute remainder to first few candidates

    requests = []
    request_metadata = []  # Track which problem, base candidate, and target

    for problem in problems:
        if problem.get('is_consistent', False):
            # Skip mutation for consistent problems
            continue

        question = problem['orig_prompt']
        skeleton = problem.get('skeleton', '')
        selected_candidates = problem.get('selected_candidates', problem.get('round_0_candidates', []))

        if not selected_candidates:
            continue

        # Each selected candidate expands to K/M variants
        variant_idx = 0
        for cand_idx, base_cand in enumerate(selected_candidates[:M]):
            base_sql = base_cand.get('sql', '')
            exec_status = get_exec_status_string(base_cand.get('exec_info', {}))

            # Calculate number of variants for this candidate
            n_variants = variants_per_candidate + (1 if cand_idx < extra_variants else 0)

            # Generate n_variants mutations from this base candidate
            for i in range(n_variants):
                target = mutation_targets[variant_idx % len(mutation_targets)]
                prompt = build_mutation_prompt_v3(
                    question=question,
                    skeleton=skeleton,
                    base_sql=base_sql,
                    exec_status=exec_status,
                    mutation_target=target
                )
                chat_prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True
                )
                requests.append(chat_prompt)
                request_metadata.append({
                    'problem_idx': problems.index(problem),
                    'mutation_target': target,
                    'base_cand_idx': cand_idx,
                })
                variant_idx += 1

    if not requests:
        print(f"\n=== Round {iteration}: All problems consistent, skipping mutation ===")
        return problems

    print(f"\n=== Round {iteration}: Mutation (generating {len(requests)} variants) ===")
    print(f"First mutation prompt example:\n{requests[0][:1500]}...")
    print("=" * 50)

    sampling_params = SamplingParams(
        n=1,  # One response per prompt since we control targets
        temperature=temperature,
        max_tokens=max_tokens,
    )

    outputs = llm.generate(requests, sampling_params)

    # Group results by problem
    problem_candidates = {i: [] for i in range(len(problems))}

    for output, meta in zip(outputs, request_metadata):
        resp = output.outputs[0].text
        problem_idx = meta['problem_idx']
        problem = problems[problem_idx]

        sql = extract_sql_from_response(resp)
        skeleton = extract_skeleton_from_sql(sql)
        db_path = problem.get('db_path')

        exec_info = {}
        if db_path and os.path.exists(db_path):
            exec_info = execute_sql_check(db_path, sql, exec_timeout)

        problem_candidates[problem_idx].append({
            'sql': sql,
            'raw_response': resp,
            'skeleton': skeleton,
            'exec_info': exec_info,
            'mutation_target': meta['mutation_target'],
        })

    # Run verifier if enabled
    if use_verifier:
        print("Running verifier...")
        all_verify_requests = []
        verify_metadata = []

        for problem_idx, cands in problem_candidates.items():
            problem = problems[problem_idx]
            question = problem['orig_prompt']

            for cand in cands:
                sql = cand['sql']
                exec_status = get_exec_status_string(cand.get('exec_info', {}))
                prompt = build_verifier_prompt_v3(question, sql, exec_status)
                chat_prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True
                )
                all_verify_requests.append(chat_prompt)
                verify_metadata.append((problem_idx, cand))

        verify_params = SamplingParams(n=1, temperature=0.1, max_tokens=256)
        verify_outputs = llm.generate(all_verify_requests, verify_params)

        for output, (problem_idx, cand) in zip(verify_outputs, verify_metadata):
            resp = output.outputs[0].text
            scores = parse_verifier_response(resp)
            cand['confidence'] = scores['confidence']
            cand['verifier_scores'] = scores

    # Update problems with new candidates and selection
    for problem_idx, cands in problem_candidates.items():
        if not cands:
            continue

        problem = problems[problem_idx]

        # Store this round's K candidates (for final majority voting / pass@K)
        # These are the expanded candidates from M -> K
        problem['current_round_candidates'] = cands

        # Select top M for next iteration's expansion
        selected = select_top_candidates_v3(cands, M, strategy='confidence')
        problem['selected_candidates'] = selected

        # Update consistency check on current round's candidates
        is_consistent, majority_skeleton, stats = check_consistency(cands)
        problem['is_consistent'] = is_consistent

    return problems


# ==============================================================================
# JSON Export
# ==============================================================================

def extract_sql_from_response(text: str) -> str:
    """Extract SQL from LLM response."""
    if not text:
        return ""
    # Try to extract from SQL code block
    sql_pattern = r'```(?:sql)?\s*(.*?)\s*```'
    sql_matches = list(re.finditer(sql_pattern, text, re.DOTALL))
    if sql_matches:
        return sql_matches[-1].group(1).strip()
    # Try to extract from answer tags
    answer_pattern = r'<answer>(.*?)</answer>'
    answer_matches = list(re.finditer(answer_pattern, text, re.DOTALL))
    if answer_matches:
        answer_text = answer_matches[-1].group(1).strip()
        sql_matches2 = list(re.finditer(sql_pattern, answer_text, re.DOTALL))
        if sql_matches2:
            return sql_matches2[-1].group(1).strip()
    return text.strip()


def export_results_to_json_v3(
    problems: List[Dict],
    output_file: str,
    data_source: str = 'spider',
) -> None:
    """
    Export V3 results to standard JSON format for evaluation.

    Uses the FINAL round's K candidates for majority voting and pass@K.
    - If mutation rounds were run: use 'current_round_candidates' (K candidates)
    - If no mutation (consistent from start): use 'round_0_candidates' (K candidates)

    Args:
        problems: List of problems with candidates
        output_file: Output JSON file path
        data_source: Dataset name ('spider' or 'bird')
    """
    results = []

    for problem in problems:
        db_id = problem.get('db_id', '')
        question = problem.get('question', '')

        # Get final round's K candidates for evaluation
        # Priority: current_round_candidates (from mutation) > round_0_candidates (initial)
        final_candidates = problem.get('current_round_candidates', [])
        if not final_candidates:
            final_candidates = problem.get('round_0_candidates', [])

        # Extract SQL from each candidate
        extracted_sqls = []
        for cand in final_candidates:
            try:
                # Candidate can be dict with 'raw_response' or 'sql' key, or string
                if isinstance(cand, dict):
                    text = cand.get('raw_response', cand.get('sql', ''))
                else:
                    text = str(cand)
                sql = extract_sql_from_response(text)
                extracted_sqls.append(sql)
            except Exception as e:
                print(f"Warning: Failed to extract SQL: {e}")
                extracted_sqls.append("")

        # Use first valid SQL as the main query
        query = next((sql for sql in extracted_sqls if sql), "")

        # Build result entry
        result_entry = {
            "db_id": db_id,
            "query": query,
            "question": question,
            "pred_sqls": extracted_sqls,
        }

        # Add gold SQL for debugging
        if 'gold_sql' in problem:
            result_entry['gold_sql'] = problem['gold_sql']

        results.append(result_entry)

    # Save to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(results)} results to: {output_file}")


# ==============================================================================
# Main Loop
# ==============================================================================

def skeleton_constrained_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    data_source: str = "spider",
    K: int = 16,
    M: int = 4,
    T: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 2048,
    tp_size: int = 1,
    dtype: str = "bfloat16",
    seed: int = 42,
    resume: bool = False,
    use_verifier: bool = True,
    consistency_threshold: float = 0.6,
    exec_timeout: float = 30.0,
    skip_mutation_if_consistent: bool = True,
    **dataset_kwargs
):
    """
    Main skeleton-constrained evolution loop.

    Args:
        model_name: Model path
        dataset_loader: Dataset loader function
        output_dir: Output directory
        data_source: Dataset name ('spider' or 'bird')
        K: Candidates per iteration
        M: Selected for next iteration
        T: Total iterations (including round 0)
        temperature: Sampling temperature
        max_tokens: Max tokens
        tp_size: Tensor parallel size
        dtype: Model dtype
        seed: Random seed
        resume: Resume from checkpoint
        use_verifier: Use LLM verifier for confidence scoring
        consistency_threshold: Threshold for skipping mutation
        exec_timeout: SQL execution timeout
        skip_mutation_if_consistent: Skip mutation for consistent problems
    """
    random.seed(seed)
    np.random.seed(seed)

    # Load model
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)

    llm = create_llm(
        model_name=model_name,
        tp_size=tp_size,
        dtype=dtype,
        seed=seed
    )

    # Load dataset
    print("Loading dataset...")
    dataset = dataset_loader(**dataset_kwargs)

    # Initialize problems
    problems = [
        {
            'orig_prompt': row['prompt'],
            'ground_truth': row['ground_truth'],
            'db_path': row.get('db_path'),
            'instruction': row.get('instruction', ''),
            'db_id': row.get('db_id', ''),
            'question': row.get('question', ''),
            'gold_sql': row.get('gold_sql', ''),
        }
        for row in dataset
    ]

    # Setup output
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Print config
    print(f"\n{'='*60}")
    print(f"Skeleton-Constrained Evolution V3 Configuration:")
    print(f"  Model: {model_name}")
    print(f"  K (candidates per iteration): {K}")
    print(f"  M (selected for next): {M}")
    print(f"  T (total iterations): {T}")
    print(f"  Temperature: {temperature}")
    print(f"  Use verifier: {use_verifier}")
    print(f"  Consistency threshold: {consistency_threshold}")
    print(f"  Skip mutation if consistent: {skip_mutation_if_consistent}")
    print(f"{'='*60}\n")

    # Round 0: Elicit
    problems = run_round_0_elicit(
        llm=llm,
        tokenizer=tokenizer,
        problems=problems,
        K=K,
        temperature=temperature,
        max_tokens=max_tokens,
        exec_timeout=exec_timeout,
    )

    # Save round 0 checkpoint
    checkpoint_file = os.path.join(checkpoint_dir, 'iter_0.pkl')
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(problems, f)
    print(f"Saved checkpoint to {checkpoint_file}")

    # Mutation rounds
    for iteration in range(1, T):
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}/{T-1}")
        print(f"{'='*60}")

        # Count consistent vs needs-mutation
        n_consistent = sum(1 for p in problems if p.get('is_consistent', False))
        n_needs_mutation = len(problems) - n_consistent
        print(f"  Consistent: {n_consistent}, Needs mutation: {n_needs_mutation}")

        if skip_mutation_if_consistent and n_needs_mutation == 0:
            print("  All problems consistent, stopping early.")
            break

        problems = run_mutation_round(
            llm=llm,
            tokenizer=tokenizer,
            problems=problems,
            K=K,
            M=M,
            temperature=temperature,
            max_tokens=max_tokens,
            iteration=iteration,
            exec_timeout=exec_timeout,
            use_verifier=use_verifier,
        )

        # Save checkpoint
        checkpoint_file = os.path.join(checkpoint_dir, f'iter_{iteration}.pkl')
        with open(checkpoint_file, 'wb') as f:
            pickle.dump(problems, f)
        print(f"Saved checkpoint to {checkpoint_file}")

    # Export final results to JSON
    output_json = os.path.join(output_dir, f'{data_source}_self_evolve_results.json')
    export_results_to_json_v3(problems, output_json, data_source=data_source)

    print(f"\n{'='*60}")
    print(f"Skeleton-Constrained Evolution Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"  - Checkpoints: {checkpoint_dir}")
    print(f"  - Predictions: {output_json}")
    print(f"{'='*60}\n")

    return problems


# ==============================================================================
# CLI Entry Point
# ==============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Skeleton-Constrained Self-Evolve V3")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="spider", choices=["spider", "bird"])
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--T", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-verifier", action="store_true")
    parser.add_argument("--consistency-threshold", type=float, default=0.6)

    args = parser.parse_args()

    # Import dataset loader
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from run_sql_self_evolve import load_spider, load_bird

    if args.dataset == "spider":
        dataset_loader = load_spider
    else:
        dataset_loader = load_bird

    skeleton_constrained_evolve_loop(
        model_name=args.model,
        dataset_loader=dataset_loader,
        output_dir=args.output,
        K=args.K,
        M=args.M,
        T=args.T,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        tp_size=args.tp_size,
        seed=args.seed,
        use_verifier=not args.no_verifier,
        consistency_threshold=args.consistency_threshold,
        split='dev',
    )
