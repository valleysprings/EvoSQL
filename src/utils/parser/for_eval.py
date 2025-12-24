#!/usr/bin/env python3
"""
Extract candidates from a single-shard checkpoint for pass@K evaluation.

Purpose:
    Extracts top-k SQL candidates from ONE checkpoint file and outputs
    JSON format suitable for pass@K evaluation scripts.

Input:
    - checkpoint.pkl: Single checkpoint pickle file (from any method: V1/V2/V3)
    - original.json: Original dataset JSON with metadata (db_id, question, gold_sql)

Output:
    - JSON file with pred_sqls and exec_infos for evaluation

See also:
    - extract_for_critic.py: Multi-shard extraction for critic training data

Usage:
    python extract_for_eval.py <checkpoint.pkl> <output.json> <original.json>
"""

import pickle
import json
import re
import sys


def extract_sql(text):
    """Extract SQL query from model response text."""
    if not text:
        return ""

    # Try SQL code block (```sql ... ```)
    pattern = r'```sql\s*(.*?)\s*```'
    matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
    if matches:
        return matches[-1].group(1).strip()

    # Try generic code block with SELECT (``` SELECT ... ```)
    pattern = r'```\s*(SELECT\s+.*?)\s*```'
    matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
    if matches:
        return matches[-1].group(1).strip()

    # Try answer tags
    answer_pattern = r'<answer>(.*?)</answer>'
    answer_matches = list(re.finditer(answer_pattern, text, re.DOTALL | re.IGNORECASE))
    if answer_matches:
        answer_text = answer_matches[-1].group(1).strip()
        # Check for SQL inside answer
        sql_pattern = r'```sql\s*(.*?)\s*```'
        sql_matches = list(re.finditer(sql_pattern, answer_text, re.DOTALL | re.IGNORECASE))
        if sql_matches:
            return sql_matches[-1].group(1).strip()
        # Check if answer contains SELECT...FROM
        if re.search(r'\bSELECT\b.*\bFROM\b', answer_text, re.IGNORECASE | re.DOTALL):
            return answer_text

    # Fallback: try to find SELECT statement with FROM clause
    # Requires SELECT ... FROM to avoid matching natural language
    pattern = r'(SELECT\s+.+?\s+FROM\s+.+?)(?:;|$)'
    matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
    if matches:
        sql = matches[-1].group(1).strip()
        # Reject if it looks like natural language (numbered steps, bullets)
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    # Return empty string if no valid SQL found
    return ""


def extract_checkpoint(checkpoint_file, output_file, original_file):
    """
    Extract candidates from checkpoint to JSON.

    Args:
        checkpoint_file: Path to pickle checkpoint file
        output_file: Path to output JSON file
        original_file: Path to original JSON with metadata
    """
    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_file}")
    with open(checkpoint_file, 'rb') as f:
        problems = pickle.load(f)

    # Load original for metadata
    with open(original_file, 'r') as f:
        original = json.load(f)

    # Extract candidates - support all methods: RSA, V2, V3, Skeleton
    # Each method stores candidates differently:
    #   - V3: top_k_candidates (sorted by confidence)
    #   - V2: candidate_history (list of rounds, each round has dicts with exec_info)
    #   - V1 (RSA): candidate_history or candidates (dicts with exec_info)

    TARGET_K = 16  # Expected number of candidates per problem

    results = []
    for prob_idx, (problem, orig) in enumerate(zip(problems, original)):
        final_cands = []

        # Priority 1: top_k_candidates (V3 Skeleton)
        if problem.get('top_k_candidates'):
            final_cands = problem.get('top_k_candidates', [])

        # Priority 2: candidate_history (V2 - use latest round, has exec_info)
        if not final_cands:
            history = problem.get('candidate_history', [])
            if history:
                # Use latest round's candidates (they have exec_info)
                latest_round = history[-1]
                if latest_round and isinstance(latest_round[0], dict):
                    final_cands = latest_round[:TARGET_K]

        # Priority 3: Direct candidates field (RSA - string format, no exec_info)
        if not final_cands:
            final_cands = problem.get('candidates', [])

        # Pad with duplicates if we have fewer than TARGET_K candidates
        # Note: Do NOT pad - evaluation will use all available candidates
        # pass@K will be computed using the available rollouts only
        if not final_cands:
            # No valid candidates - this problem will score 0
            print(f"  Warning: Problem {prob_idx} has no candidates (will score 0)")
            results.append({
                'db_id': orig['db_id'],
                'question': orig['question'],
                'query': "",
                'pred_sqls': [],
                'exec_infos': [],
                'gold_sql': orig.get('gold_sql', '')
            })
            continue

        # Extract SQL and exec_info from candidates
        extracted = []
        exec_infos = []
        for cand in final_cands:
            if isinstance(cand, dict):
                # V2/V3/Skeleton dict format
                text = cand.get('raw_response', cand.get('sql', ''))
                # Extract exec_info for fast evaluation (skip re-execution)
                exec_info = cand.get('exec_info', {})
                exec_infos.append({
                    'result': exec_info.get('result'),  # Actual execution result
                    'has_result': exec_info.get('has_result', False),
                    'syntax_valid': exec_info.get('syntax_valid', False),
                })
            else:
                # Legacy string format (old RSA checkpoints without exec_info)
                text = str(cand)
                exec_infos.append({
                    'result': None,
                    'has_result': False,
                    'syntax_valid': False,
                })
            extracted.append(extract_sql(text))

        results.append({
            'db_id': orig['db_id'],
            'question': orig['question'],
            'query': extracted[0] if extracted else "",
            'pred_sqls': extracted,
            'exec_infos': exec_infos,  # Include pre-computed execution results
            'gold_sql': orig.get('gold_sql', '')
        })

    # Save
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Print summary with min/max candidates
    if results:
        n_cands = [len(r['pred_sqls']) for r in results]
        print(f"✓ Extracted {len(results)} results (candidates per problem: min={min(n_cands)}, max={max(n_cands)})")


def main():
    if len(sys.argv) < 4:
        print("Usage: python extract_checkpoint.py <checkpoint.pkl> <output.json> <original.json>")
        sys.exit(1)

    checkpoint_file = sys.argv[1]
    output_file = sys.argv[2]
    original_file = sys.argv[3]

    extract_checkpoint(checkpoint_file, output_file, original_file)


if __name__ == '__main__':
    main()
