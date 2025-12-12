"""
Build Critic Training Data from Debug Logs.

This script processes debug logs from v3 self-evolve experiments and generates
training data for a critic model that learns to:
1. Score SQL correctness accurately (instead of always giving 10)
2. Identify specific clause-level errors
3. Suggest mutation targets for improvement

Usage:
    python src/sql-repair/detector/build_critic_data.py \
        --debug-dir logs/debug/limit200/v3/bird/origin \
        --output data/critic_training/bird_v3_critic.jsonl \
        --models qwen3-4b,qwen3-30b
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict
from tqdm import tqdm

# Add paths for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.dirname(__file__))

try:
    from error_types import ClauseType, ErrorType
    from clause_detector import ClauseErrorDetector
except ImportError:
    try:
        from detector.error_types import ClauseType, ErrorType
        from detector.clause_detector import ClauseErrorDetector
    except ImportError:
        ClauseErrorDetector = None
        print("Warning: Could not import ClauseErrorDetector, error analysis will be skipped")


def load_debug_logs(debug_dir: str, models: List[str] = None) -> List[Dict]:
    """
    Load debug logs from specified directory.

    Args:
        debug_dir: Directory containing model subdirectories with debug.jsonl files
        models: List of model names to include (None = all)

    Returns:
        List of debug entries
    """
    entries = []
    debug_path = Path(debug_dir)

    if not debug_path.exists():
        print(f"Warning: Debug directory not found: {debug_dir}")
        return entries

    # Find all debug.jsonl files
    for model_dir in debug_path.iterdir():
        if not model_dir.is_dir():
            continue

        model_name = model_dir.name
        if models and model_name not in models:
            continue

        debug_file = model_dir / 'debug.jsonl'
        if not debug_file.exists():
            continue

        print(f"Loading {debug_file}...")
        with open(debug_file, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    entry['model'] = model_name
                    entries.append(entry)
                except json.JSONDecodeError:
                    continue

    return entries


def deduplicate_entries(entries: List[Dict]) -> List[Dict]:
    """
    Deduplicate entries by (question, pred_sql) pair.
    Keep unique combinations to avoid training on duplicates.
    """
    seen = set()
    unique = []

    for entry in entries:
        key = (entry.get('question', ''), entry.get('pred_sql', ''))
        if key not in seen:
            seen.add(key)
            unique.append(entry)

    return unique


def analyze_errors(pred_sql: str, gold_sql: str, question: str) -> Dict:
    """
    Analyze clause-level errors between pred and gold SQL.

    Returns:
        Dict with error analysis
    """
    if ClauseErrorDetector is None:
        return {'error_analysis': 'unavailable', 'errors': []}

    try:
        detector = ClauseErrorDetector()
        result = detector.detect_with_gold(
            pred_sql=pred_sql,
            gold_sql=gold_sql,
            question=question,
        )

        errors = []
        for err in result.clause_errors:
            errors.append({
                'clause': err.clause.value if hasattr(err.clause, 'value') else str(err.clause),
                'error_type': err.error_type.value if hasattr(err.error_type, 'value') else str(err.error_type),
                'description': err.description,
                'original': err.original,
                'suggested': err.suggested,
            })

        return {
            'is_correct': result.is_correct,
            'errors': errors,
            'error_count': len(errors),
        }
    except Exception as e:
        return {'error_analysis': f'failed: {str(e)}', 'errors': []}


def infer_correct_score(entry: Dict) -> int:
    """
    Infer what the correct score should be based on execution results.

    Scoring logic:
    - matches_gold == True -> 10 (correct)
    - syntax error / empty result -> 1-3
    - wrong result but valid SQL -> 4-6
    - partially correct (some overlap) -> 7-8
    """
    if entry.get('matches_gold', False):
        return 10

    cand_result = entry.get('cand_result_preview', '')
    gold_result = entry.get('gold_result_preview', '')

    # Check for obvious errors
    if 'None' in str(cand_result) or '[]' in str(cand_result):
        return 2  # Empty or null result

    if 'error' in str(cand_result).lower():
        return 1  # Execution error

    # If we have results but they don't match
    if cand_result and gold_result:
        # Try to estimate partial correctness
        try:
            cand_rows = eval(cand_result) if isinstance(cand_result, str) else cand_result
            gold_rows = eval(gold_result) if isinstance(gold_result, str) else gold_result

            if len(cand_rows) == len(gold_rows):
                return 5  # Same row count but wrong values
            elif len(cand_rows) > 0:
                return 4  # Different row count
        except:
            pass

    return 3  # Default for wrong results


def infer_mutation_target(errors: List[Dict]) -> str:
    """
    Infer the best mutation target based on detected errors.

    Returns:
        One of: SELECT, WHERE, JOIN, GROUP_BY, ORDER_BY, HAVING, FROM, GENERAL, NONE
    """
    if not errors:
        return "NONE"

    # Priority order for mutation targets
    priority = {
        'WHERE': 1,
        'JOIN': 2,
        'SELECT': 3,
        'GROUP_BY': 4,
        'FROM': 5,
        'HAVING': 6,
        'ORDER_BY': 7,
        'LIMIT': 8,
    }

    target_scores = defaultdict(int)
    for err in errors:
        clause = err.get('clause', 'GENERAL')
        if clause in priority:
            target_scores[clause] += 1

    if not target_scores:
        return "GENERAL"

    # Return the most frequent error clause
    return max(target_scores.keys(), key=lambda x: (target_scores[x], -priority.get(x, 99)))


def build_training_example(entry: Dict) -> Dict:
    """
    Build a single training example from a debug entry.

    Returns:
        Training example dict with:
        - input fields (question, sql, exec_result)
        - target fields (correct_score, mutation_target, error_analysis)
    """
    pred_sql = entry.get('pred_sql', '')
    gold_sql = entry.get('gold_sql', '')
    question = entry.get('question', '')

    # Analyze errors
    error_analysis = analyze_errors(pred_sql, gold_sql, question)

    # Infer correct score
    correct_score = infer_correct_score(entry)

    # Infer mutation target
    mutation_target = infer_mutation_target(error_analysis.get('errors', []))

    # Build training example
    example = {
        # Identifiers
        'db_id': entry.get('db_id', ''),
        'prob_idx': entry.get('prob_idx', -1),
        'model': entry.get('model', ''),

        # Input (what the model sees)
        'question': question,
        'pred_sql': pred_sql,
        'exec_result': entry.get('cand_result_preview', ''),

        # Ground truth (what the model should learn)
        'gold_sql': gold_sql,
        'gold_result': entry.get('gold_result_preview', ''),
        'matches_gold': entry.get('matches_gold', False),

        # Model's original (wrong) prediction
        'original_score': entry.get('confidence', 10),
        'original_target': entry.get('next_target', 'NONE'),

        # Correct labels for training
        'correct_score': correct_score,
        'correct_target': mutation_target,

        # Error analysis
        'error_analysis': error_analysis,

        # Metadata
        'iteration': entry.get('iteration', 0),
        'phase': entry.get('phase', ''),
        'type': entry.get('type', ''),
    }

    return example


def main():
    parser = argparse.ArgumentParser(description="Build Critic Training Data")

    parser.add_argument('--debug-dir', type=str, required=True,
                       help='Directory containing debug logs (e.g., logs/debug/limit200/v3/bird/origin)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSONL file path')
    parser.add_argument('--models', type=str, default=None,
                       help='Comma-separated list of models to include (default: all)')
    parser.add_argument('--deduplicate', action='store_true', default=True,
                       help='Deduplicate by (question, pred_sql) pair')
    parser.add_argument('--analyze-errors', action='store_true', default=True,
                       help='Analyze clause-level errors (requires clause_detector)')

    args = parser.parse_args()

    # Parse models
    models = None
    if args.models:
        models = [m.strip() for m in args.models.split(',')]

    # Load debug logs
    print(f"Loading debug logs from: {args.debug_dir}")
    entries = load_debug_logs(args.debug_dir, models)
    print(f"Loaded {len(entries)} entries")

    if not entries:
        print("No entries found, exiting")
        return

    # Deduplicate
    if args.deduplicate:
        original_count = len(entries)
        entries = deduplicate_entries(entries)
        print(f"Deduplicated: {original_count} -> {len(entries)} entries")

    # Build training examples
    print("Building training examples...")
    examples = []
    stats = defaultdict(int)

    for entry in tqdm(entries):
        example = build_training_example(entry)
        examples.append(example)

        # Track statistics
        stats['total'] += 1
        stats[f"type_{entry.get('type', 'unknown')}"] += 1
        stats[f"model_{entry.get('model', 'unknown')}"] += 1
        if example['matches_gold']:
            stats['correct'] += 1
        else:
            stats['incorrect'] += 1
        stats[f"target_{example['correct_target']}"] += 1

    # Save output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving to: {args.output}")
    with open(args.output, 'w') as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')

    # Print statistics
    print("\n" + "="*60)
    print("Statistics:")
    print("="*60)
    for key, value in sorted(stats.items()):
        print(f"  {key}: {value}")
    print("="*60)

    # Print score distribution analysis
    score_dist = defaultdict(int)
    for example in examples:
        score_dist[example['correct_score']] += 1

    print("\nCorrect Score Distribution:")
    for score in sorted(score_dist.keys()):
        count = score_dist[score]
        pct = count / len(examples) * 100
        print(f"  Score {score}: {count} ({pct:.1f}%)")

    print(f"\nTotal examples: {len(examples)}")
    print(f"Output saved to: {args.output}")


if __name__ == '__main__':
    main()
