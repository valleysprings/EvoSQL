#!/usr/bin/env python3
"""
Extract all candidates from multi-shard checkpoints for critic/detector training.

Purpose:
    Extracts ALL candidates (valid and invalid) from MULTIPLE checkpoint shards,
    evaluates them against gold SQL, and outputs JSONL for critic model training.

    Key differences from extract_for_eval.py:
    - Processes multiple shards in parallel (--num-shards)
    - Extracts ALL candidates from pool (not just top-k)
    - Evaluates each candidate against gold SQL (matches_gold)
    - Rich output with confidence, verifier_scores, source info

Input:
    - checkpoint-dir: Directory containing shard_0/, shard_1/, ... subdirectories
    - Each shard has checkpoints/iter_*.pkl files

Output:
    - JSONL file with one entry per candidate, including:
      - pred_sql, gold_sql, matches_gold
      - confidence, verifier_scores, skeleton
      - source (elicit/mutate), mutation_target

See also:
    - extract_for_eval.py: Single-shard extraction for pass@K evaluation

Usage:
    python extract_for_critic.py \\
        --checkpoint-dir eval_tmp/inference/full/v3/qwen3-4b/origin/synsql \\
        --output data/critic/synsql/qwen3-4b.jsonl \\
        --num-shards 16
"""

import os
import sys
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add paths - need to find src/self-evolve for loading checkpoints
_script_dir = os.path.dirname(__file__)
_src_dir = os.path.dirname(os.path.dirname(_script_dir))  # src/
_self_evolve_dir = os.path.join(_src_dir, 'self-evolve')
sys.path.insert(0, _self_evolve_dir)
sys.path.insert(0, _src_dir)


def execute_sql(sql: str, db_path: str, timeout: float = 30.0) -> Optional[List]:
    """Execute SQL and return result."""
    import sqlite3
    import signal

    if not sql or not db_path or not os.path.exists(db_path):
        return None

    def timeout_handler(signum, frame):
        raise TimeoutError("SQL execution timed out")

    try:
        # Set timeout
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(int(timeout))

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        conn.close()

        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

        return result
    except Exception as e:
        return None


def normalize_result(result: Any) -> Optional[str]:
    """Normalize result for comparison."""
    if result is None:
        return None
    try:
        if isinstance(result, list):
            # Sort and convert to string
            sorted_result = sorted([tuple(row) for row in result])
            return str(sorted_result)
        return str(result)
    except:
        return str(result)


def check_matches_gold(pred_result: Any, gold_result: Any) -> bool:
    """Check if prediction matches gold."""
    if pred_result is None or gold_result is None:
        return False

    pred_norm = normalize_result(pred_result)
    gold_norm = normalize_result(gold_result)

    return pred_norm == gold_norm


def extract_from_checkpoint(
    checkpoint_path: str,
    shard_id: int,
    eval_gold: bool = True,
) -> List[Dict]:
    """
    Extract all candidates from a single checkpoint file.

    Args:
        checkpoint_path: Path to checkpoint pickle file
        shard_id: Shard ID for this checkpoint
        eval_gold: Whether to evaluate against gold SQL

    Returns:
        List of candidate entries
    """
    entries = []

    if not os.path.exists(checkpoint_path):
        print(f"Warning: Checkpoint not found: {checkpoint_path}")
        return entries

    with open(checkpoint_path, 'rb') as f:
        problems = pickle.load(f)

    for prob_idx, problem in enumerate(problems):
        db_id = problem.get('db_id', '')
        question = problem.get('question', problem.get('orig_prompt', ''))
        gold_sql = problem.get('gold_sql', '')
        db_path = problem.get('db_path', '')

        # Get gold result if evaluating
        gold_result = None
        if eval_gold and gold_sql and db_path:
            gold_result = execute_sql(gold_sql, db_path)

        # Get all candidates from pool
        pool = problem.get('pool')
        if pool is None:
            continue

        all_candidates = pool.candidates if hasattr(pool, 'candidates') else []

        for cand in all_candidates:
            pred_sql = cand.get('sql', '')
            exec_info = cand.get('exec_info', {})

            # Get prediction result
            pred_result = exec_info.get('result')

            # Check if matches gold
            matches_gold = False
            if eval_gold and gold_result is not None:
                matches_gold = check_matches_gold(pred_result, gold_result)

            entry = {
                'prob_idx': prob_idx,
                'shard_id': shard_id,
                'db_id': db_id,
                'question': question[:500],  # Truncate long questions
                'gold_sql': gold_sql,
                'pred_sql': pred_sql,
                'skeleton': cand.get('skeleton', ''),

                # Verifier outputs
                'confidence': cand.get('confidence', 0),
                'verifier_scores': cand.get('verifier_scores', {}),
                'next_target': cand.get('next_target', ''),
                'issues': cand.get('issues', '')[:500] if cand.get('issues') else '',

                # Execution info
                'valid': cand.get('valid', False),
                'syntax_valid': exec_info.get('syntax_valid', False),
                'has_result': exec_info.get('has_result', False),
                'error_msg': exec_info.get('error_msg', ''),

                # Results
                'exec_result': str(pred_result)[:200] if pred_result else None,
                'gold_result': str(gold_result)[:200] if gold_result else None,
                'matches_gold': matches_gold,

                # Source info
                'source': cand.get('source', ''),
                'mutation_target': str(cand.get('mutation_target', '')),
            }

            entries.append(entry)

    return entries


def extract_shard(args):
    """Worker function for parallel extraction."""
    checkpoint_dir, shard_id, eval_gold = args
    checkpoint_path = os.path.join(checkpoint_dir, f'shard_{shard_id}', 'checkpoints', 'iter_3.pkl')

    # Try different iteration files
    if not os.path.exists(checkpoint_path):
        for i in [2, 1, 0]:
            alt_path = os.path.join(checkpoint_dir, f'shard_{shard_id}', 'checkpoints', f'iter_{i}.pkl')
            if os.path.exists(alt_path):
                checkpoint_path = alt_path
                break

    return extract_from_checkpoint(checkpoint_path, shard_id, eval_gold)


def main():
    parser = argparse.ArgumentParser(
        description="Extract all candidates from checkpoints for critic training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--checkpoint-dir', type=str, required=True,
                       help='Base directory containing shard_* subdirectories')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSONL file path')
    parser.add_argument('--num-shards', type=int, required=True,
                       help='Number of shards to process')
    parser.add_argument('--no-eval', action='store_true',
                       help='Skip gold SQL evaluation (faster but no matches_gold)')
    parser.add_argument('--workers', type=int, default=8,
                       help='Number of parallel workers')

    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    output_path = Path(args.output)

    if not checkpoint_dir.exists():
        print(f"Error: Directory not found: {checkpoint_dir}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"Extracting candidates from checkpoints")
    print("=" * 72)
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"Output: {output_path}")
    print(f"Num shards: {args.num_shards}")
    print(f"Eval gold: {not args.no_eval}")
    print("=" * 72)

    # Prepare tasks
    tasks = [
        (str(checkpoint_dir), shard_id, not args.no_eval)
        for shard_id in range(args.num_shards)
    ]

    # Extract from all shards
    all_entries = []

    if args.workers > 1:
        # Parallel extraction
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(extract_shard, task): task[1] for task in tasks}

            for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting"):
                shard_id = futures[future]
                try:
                    entries = future.result()
                    all_entries.extend(entries)
                    print(f"  Shard {shard_id}: {len(entries)} candidates")
                except Exception as e:
                    print(f"  Shard {shard_id}: Error - {e}")
    else:
        # Sequential extraction
        for task in tqdm(tasks, desc="Extracting"):
            shard_id = task[1]
            try:
                entries = extract_shard(task)
                all_entries.extend(entries)
                print(f"  Shard {shard_id}: {len(entries)} candidates")
            except Exception as e:
                print(f"  Shard {shard_id}: Error - {e}")

    # Save output
    print(f"\nSaving {len(all_entries)} candidates to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in all_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    # Print statistics
    print("\n" + "=" * 72)
    print("Statistics:")
    print("=" * 72)

    total = len(all_entries)
    valid = sum(1 for e in all_entries if e['valid'])
    matches = sum(1 for e in all_entries if e['matches_gold'])
    high_conf = sum(1 for e in all_entries if e['confidence'] >= 8)
    high_conf_wrong = sum(1 for e in all_entries if e['confidence'] >= 8 and not e['matches_gold'])

    print(f"  Total candidates: {total}")
    print(f"  Valid (syntax ok): {valid} ({valid/total*100:.1f}%)")
    print(f"  Matches gold: {matches} ({matches/total*100:.1f}%)")
    print(f"  High confidence (>=8): {high_conf} ({high_conf/total*100:.1f}%)")
    print(f"  High conf but wrong: {high_conf_wrong} ({high_conf_wrong/total*100:.1f}%)")

    # Confidence distribution
    from collections import Counter
    conf_dist = Counter(e['confidence'] for e in all_entries)
    print("\n  Confidence distribution:")
    for conf in sorted(conf_dist.keys()):
        print(f"    {conf}: {conf_dist[conf]}")

    print("=" * 72)
    print(f"Done! Output: {output_path}")


if __name__ == '__main__':
    main()
