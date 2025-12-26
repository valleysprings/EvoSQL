#!/usr/bin/env python3
"""
Test script to verify the annotation prompt format.

Usage:
    python src/multi_turn/trainer/detector/data_gen/test_prompt_format.py \
        --input data/critic-data/.../all_candidates.jsonl \
        --num 3
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))

from multi_turn.trainer.detector.data_gen.external_annotate import build_annotation_prompt, ANNOTATION_PROMPT


def main():
    parser = argparse.ArgumentParser(description="Test annotation prompt format")
    parser.add_argument('--input', type=str, required=True,
                       help='Input JSONL file')
    parser.add_argument('--num', type=int, default=1,
                       help='Number of examples to show')
    args = parser.parse_args()

    # Load a few entries
    entries = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= args.num:
                break
            try:
                entries.append(json.loads(line.strip()))
            except:
                continue

    print("=" * 80)
    print("Testing Annotation Prompt Format")
    print("=" * 80)

    for i, entry in enumerate(entries):
        print(f"\n{'='*80}")
        print(f"Example {i+1}")
        print("=" * 80)

        # Show entry fields
        print("\n[Entry Fields]")
        print(f"  - question length: {len(entry.get('question', ''))}")
        print(f"  - pred_sql: {entry.get('pred_sql', 'N/A')[:100]}...")
        print(f"  - gold_sql: {entry.get('gold_sql', 'N/A')[:100]}...")
        print(f"  - matches_gold: {entry.get('matches_gold', 'N/A')}")
        print(f"  - exec_result: {str(entry.get('exec_result', 'N/A'))[:50]}...")

        # Build and show prompt
        prompt = build_annotation_prompt(entry)

        print("\n[Generated Prompt]")
        print("-" * 80)
        # Show first 2000 chars of prompt
        if len(prompt) > 2000:
            print(prompt[:2000])
            print(f"\n... (truncated, total {len(prompt)} chars)")
        else:
            print(prompt)
        print("-" * 80)

        # Check if schema is present
        has_schema = "Database Schema:" in entry.get('question', '') or \
                     "CREATE TABLE" in entry.get('question', '') or \
                     "Table:" in entry.get('question', '')

        print("\n[Validation]")
        print(f"  - Contains schema info: {'✓' if has_schema else '✗ WARNING: No schema found!'}")
        print(f"  - Contains pred_sql: {'✓' if entry.get('pred_sql') else '✗'}")
        print(f"  - Contains gold_sql: {'✓' if entry.get('gold_sql') else '✗'}")

    print("\n" + "=" * 80)
    print("Test Complete")
    print("=" * 80)


if __name__ == '__main__':
    main()
