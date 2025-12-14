"""
Build Critic Training Data from extracted checkpoint data.

This script processes the extracted candidate data and generates
training data for a critic model that learns to:
1. Score SQL correctness accurately (instead of always giving 10)
2. Identify specific clause-level errors
3. Suggest mutation targets for improvement

Usage:
    # From extracted checkpoint data
    python src/sql-repair/detector/build_critic_data.py \
        --input data/critic-data/full/v3/synsql/origin/qwen3-4b/all_candidates.jsonl \
        --output data/critic-data/full/v3/synsql/origin/qwen3-4b/critic_training.jsonl

    # Filter options
    python src/sql-repair/detector/build_critic_data.py \
        --input all_candidates.jsonl \
        --output critic_training.jsonl \
        --min-confidence 8 \
        --only-wrong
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
    from debug.error_types import ClauseType, ErrorType
    from debug.clause_detector import ClauseErrorDetector
except ImportError:
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../debug'))
        from error_types import ClauseType, ErrorType
        from clause_detector import ClauseErrorDetector
    except ImportError:
        ClauseErrorDetector = None
        print("Warning: Could not import ClauseErrorDetector, error analysis will be skipped")


def analyze_errors(pred_sql: str, gold_sql: str, question: str) -> Dict:
    """
    Analyze clause-level errors between pred and gold SQL.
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
    - syntax error / invalid -> 1-2
    - empty result -> 2-3
    - wrong result but valid SQL -> 3-6
    """
    if entry.get('matches_gold', False):
        return 10

    # Check for syntax errors
    if not entry.get('syntax_valid', False):
        return 1

    # Check for execution errors
    if entry.get('error_msg'):
        return 2

    # Check for empty results
    exec_result = entry.get('exec_result', '')
    if not exec_result or exec_result == 'None' or exec_result == '[]':
        return 2

    # Valid SQL but wrong result - use confidence as hint
    confidence = entry.get('confidence', 0)
    if confidence >= 8:
        # High confidence but wrong - score should be lower
        return 4
    elif confidence >= 5:
        return 3
    else:
        return 3  # Low confidence wrong is expected


def infer_mutation_target(errors: List[Dict], entry: Dict) -> str:
    """
    Infer the best mutation target based on detected errors or model prediction.
    """
    if errors:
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

        if target_scores:
            return max(target_scores.keys(), key=lambda x: (target_scores[x], -priority.get(x, 99)))

    # Fallback to model's next_target
    next_target = entry.get('next_target', '')
    if next_target and next_target != 'NONE':
        return next_target

    return "GENERAL"


def build_training_example(entry: Dict, analyze: bool = True) -> Dict:
    """
    Build a single training example from a candidate entry.
    """
    pred_sql = entry.get('pred_sql', '')
    gold_sql = entry.get('gold_sql', '')
    question = entry.get('question', '')

    # Analyze errors if requested
    error_analysis = {}
    if analyze and pred_sql and gold_sql:
        error_analysis = analyze_errors(pred_sql, gold_sql, question)

    # Infer correct score
    correct_score = infer_correct_score(entry)

    # Infer mutation target
    mutation_target = infer_mutation_target(error_analysis.get('errors', []), entry)

    example = {
        # Identifiers
        'prob_idx': entry.get('prob_idx', -1),
        'shard_id': entry.get('shard_id', -1),
        'db_id': entry.get('db_id', ''),

        # Input (what the model sees)
        'question': question,
        'pred_sql': pred_sql,
        'skeleton': entry.get('skeleton', ''),
        'exec_result': entry.get('exec_result', ''),

        # Ground truth
        'gold_sql': gold_sql,
        'gold_result': entry.get('gold_result', ''),
        'matches_gold': entry.get('matches_gold', False),

        # Model's original prediction
        'original_confidence': entry.get('confidence', 0),
        'original_scores': entry.get('verifier_scores', {}),
        'original_next_target': entry.get('next_target', ''),
        'original_issues': entry.get('issues', ''),

        # Correct labels for training
        'correct_score': correct_score,
        'correct_target': mutation_target,

        # Error analysis
        'error_analysis': error_analysis,

        # Metadata
        'valid': entry.get('valid', False),
        'syntax_valid': entry.get('syntax_valid', False),
        'source': entry.get('source', ''),
        'mutation_target': entry.get('mutation_target', ''),
    }

    return example


def main():
    parser = argparse.ArgumentParser(
        description="Build Critic Training Data from extracted checkpoint data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('--input', type=str, required=True,
                       help='Input JSONL file (from extract_from_checkpoint.py)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSONL file for training')

    # Filtering options
    parser.add_argument('--min-confidence', type=int, default=0,
                       help='Minimum confidence score to include (default: 0 = all)')
    parser.add_argument('--only-wrong', action='store_true',
                       help='Only include wrong predictions (matches_gold=False)')
    parser.add_argument('--only-valid', action='store_true',
                       help='Only include syntactically valid SQL')
    parser.add_argument('--only-high-conf-wrong', action='store_true',
                       help='Only include high confidence (>=8) but wrong predictions')

    # Processing options
    parser.add_argument('--no-analyze', action='store_true',
                       help='Skip clause-level error analysis (faster)')
    parser.add_argument('--deduplicate', action='store_true',
                       help='Deduplicate by (question, pred_sql) pair')

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Building Critic Training Data")
    print("=" * 72)
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Min confidence: {args.min_confidence}")
    print(f"Only wrong: {args.only_wrong}")
    print(f"Only valid: {args.only_valid}")
    print(f"Only high-conf-wrong: {args.only_high_conf_wrong}")
    print(f"Analyze errors: {not args.no_analyze}")
    print(f"Deduplicate: {args.deduplicate}")
    print("=" * 72)

    # Load input data
    print("\nLoading input data...")
    entries = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entries.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    print(f"Loaded {len(entries)} entries")

    # Apply filters
    filtered = entries

    if args.min_confidence > 0:
        filtered = [e for e in filtered if e.get('confidence', 0) >= args.min_confidence]
        print(f"After min-confidence filter: {len(filtered)}")

    if args.only_wrong:
        filtered = [e for e in filtered if not e.get('matches_gold', False)]
        print(f"After only-wrong filter: {len(filtered)}")

    if args.only_valid:
        filtered = [e for e in filtered if e.get('valid', False)]
        print(f"After only-valid filter: {len(filtered)}")

    if args.only_high_conf_wrong:
        filtered = [e for e in filtered
                   if e.get('confidence', 0) >= 8 and not e.get('matches_gold', False)]
        print(f"After only-high-conf-wrong filter: {len(filtered)}")

    # Deduplicate
    if args.deduplicate:
        seen = set()
        unique = []
        for e in filtered:
            key = (e.get('question', ''), e.get('pred_sql', ''))
            if key not in seen:
                seen.add(key)
                unique.append(e)
        filtered = unique
        print(f"After deduplicate: {len(filtered)}")

    if not filtered:
        print("No entries after filtering, exiting")
        return

    # Build training examples
    print("\nBuilding training examples...")
    examples = []
    stats = defaultdict(int)

    for entry in tqdm(filtered, desc="Processing"):
        example = build_training_example(entry, analyze=not args.no_analyze)
        examples.append(example)

        # Track statistics
        stats['total'] += 1
        if example['matches_gold']:
            stats['correct'] += 1
        else:
            stats['incorrect'] += 1
        stats[f"score_{example['correct_score']}"] += 1
        stats[f"target_{example['correct_target']}"] += 1

    # Save output
    print(f"\nSaving to: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')

    # Print statistics
    print("\n" + "=" * 72)
    print("Statistics:")
    print("=" * 72)
    for key, value in sorted(stats.items()):
        print(f"  {key}: {value}")

    # Score distribution
    print("\nCorrect Score Distribution:")
    for score in range(11):
        key = f"score_{score}"
        if key in stats:
            pct = stats[key] / len(examples) * 100
            print(f"  Score {score}: {stats[key]} ({pct:.1f}%)")

    print("=" * 72)
    print(f"Total examples: {len(examples)}")
    print(f"Output saved to: {output_path}")


if __name__ == '__main__':
    main()
