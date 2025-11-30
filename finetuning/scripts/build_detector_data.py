#!/usr/bin/env python3
"""
Phase 1: Build Training Data for Clause-Level Error Detector

This script takes the error_cases.jsonl from Phase 0 and:
1. Loads error cases with clause-level error labels
2. Loads correct cases for balance
3. Formats them into SFT training data for the detector
4. Outputs training/eval splits

Usage:
    python finetuning/scripts/build_detector_data.py \
        --error-cases finetuning/data/error_cases.jsonl \
        --correct-cases finetuning/data/correct_cases.jsonl \
        --output finetuning/data/detector_train.jsonl
"""

import os
import sys
import json
import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "sql-repair"))

try:
    from detector.sql_parser import SQLParser
    from detector.clause_detector import ClauseErrorDetector
    from detector.error_types import ClauseType, ErrorType
except ImportError as e:
    print(f"Warning: Could not import sql-repair modules: {e}")
    ClauseErrorDetector = None


# Detector training prompt template
DETECTOR_SYSTEM_PROMPT = """You are a SQL error detection expert. Analyze the given SQL query and identify any clause-level errors.

For each error found, specify:
- clause: Which SQL clause has the error (SELECT, FROM, WHERE, JOIN, GROUP_BY, ORDER_BY, HAVING, LIMIT)
- error_type: Specific error type
- description: What is wrong and why

Output your analysis in JSON format."""

DETECTOR_USER_TEMPLATE = """Question: {question}

Database Schema:
{schema}

SQL Query to analyze:
```sql
{sql}
```

Analyze this SQL query and identify any errors."""

DETECTOR_OUTPUT_TEMPLATE = """{
  "is_correct": {is_correct},
  "clause_errors": {clause_errors},
  "confidence": {confidence}
}"""


@dataclass
class DetectorTrainingSample:
    """A single training sample for the detector."""
    system_prompt: str
    user_input: str
    assistant_output: str
    metadata: Dict


def load_error_cases(file_path: str) -> List[Dict]:
    """Load error cases from JSONL file."""
    cases = []
    with open(file_path, 'r') as f:
        for line in f:
            cases.append(json.loads(line))
    return cases


def load_correct_cases(file_path: str) -> List[Dict]:
    """Load correct cases from JSONL file."""
    cases = []
    with open(file_path, 'r') as f:
        for line in f:
            cases.append(json.loads(line))
    return cases


def build_detector_sample(
    question: str,
    schema: str,
    pred_sql: str,
    gold_sql: str,
    is_correct: bool,
    clause_errors: List[Dict],
    error_type: str = "",
) -> DetectorTrainingSample:
    """Build a single detector training sample."""

    # Format user input
    user_input = DETECTOR_USER_TEMPLATE.format(
        question=question,
        schema=schema if schema else "(Schema not available)",
        sql=pred_sql,
    )

    # Format output
    if is_correct:
        output_dict = {
            "is_correct": True,
            "clause_errors": [],
            "confidence": 0.95
        }
    else:
        # Format clause errors
        formatted_errors = []
        for err in clause_errors:
            formatted_errors.append({
                "clause": err.get('clause', 'SELECT'),
                "error_type": err.get('error_type', 'UNKNOWN'),
                "description": err.get('description', ''),
                "original": err.get('original', ''),
                "suggested": err.get('suggested', ''),
            })

        # If no specific errors but marked as incorrect
        if not formatted_errors and not is_correct:
            formatted_errors = [{
                "clause": "SELECT",
                "error_type": error_type if error_type else "SEMANTIC_ERROR",
                "description": "SQL does not match expected output",
                "original": pred_sql,
                "suggested": gold_sql,
            }]

        output_dict = {
            "is_correct": False,
            "clause_errors": formatted_errors,
            "confidence": 0.85
        }

    assistant_output = json.dumps(output_dict, indent=2, ensure_ascii=False)

    return DetectorTrainingSample(
        system_prompt=DETECTOR_SYSTEM_PROMPT,
        user_input=user_input,
        assistant_output=assistant_output,
        metadata={
            "gold_sql": gold_sql,
            "is_correct": is_correct,
            "num_errors": len(output_dict.get('clause_errors', [])),
            "error_types": [e.get('error_type', '') for e in output_dict.get('clause_errors', [])],
        }
    )


def format_for_sft(sample: DetectorTrainingSample, format_type: str = "alpaca") -> Dict:
    """Format sample for SFT training."""

    if format_type == "alpaca":
        # Alpaca format: instruction, input, output
        return {
            "instruction": sample.system_prompt,
            "input": sample.user_input,
            "output": sample.assistant_output,
            "metadata": sample.metadata,
        }
    elif format_type == "chat":
        # Chat format: messages list
        return {
            "messages": [
                {"role": "system", "content": sample.system_prompt},
                {"role": "user", "content": sample.user_input},
                {"role": "assistant", "content": sample.assistant_output},
            ],
            "metadata": sample.metadata,
        }
    elif format_type == "sharegpt":
        # ShareGPT format
        return {
            "conversations": [
                {"from": "system", "value": sample.system_prompt},
                {"from": "human", "value": sample.user_input},
                {"from": "gpt", "value": sample.assistant_output},
            ],
            "metadata": sample.metadata,
        }
    else:
        raise ValueError(f"Unknown format type: {format_type}")


def build_detector_dataset(
    error_cases: List[Dict],
    correct_cases: List[Dict],
    output_file: str,
    eval_ratio: float = 0.1,
    balance_ratio: float = 0.3,
    format_type: str = "alpaca",
    seed: int = 42,
):
    """
    Build the complete detector training dataset.

    Args:
        error_cases: List of error cases from Phase 0
        correct_cases: List of correct cases from Phase 0
        output_file: Output JSONL file path
        eval_ratio: Ratio of samples for evaluation
        balance_ratio: Target ratio of correct samples in output
        format_type: Output format (alpaca, chat, sharegpt)
        seed: Random seed
    """
    random.seed(seed)

    print(f"\nBuilding detector training data...")
    print(f"  Error cases: {len(error_cases)}")
    print(f"  Correct cases: {len(correct_cases)}")

    # Build samples from error cases
    error_samples = []
    for case in tqdm(error_cases, desc="Processing error cases"):
        sample = build_detector_sample(
            question=case.get('question', ''),
            schema=case.get('schema', ''),
            pred_sql=case.get('pred_sql', ''),
            gold_sql=case.get('gold_sql', ''),
            is_correct=False,
            clause_errors=case.get('clause_errors', []),
            error_type=case.get('error_type', ''),
        )
        formatted = format_for_sft(sample, format_type)
        error_samples.append(formatted)

    # Build samples from correct cases
    correct_samples = []
    for case in tqdm(correct_cases, desc="Processing correct cases"):
        sample = build_detector_sample(
            question=case.get('question', ''),
            schema=case.get('schema', ''),
            pred_sql=case.get('pred_sql', ''),
            gold_sql=case.get('gold_sql', ''),
            is_correct=True,
            clause_errors=[],
        )
        formatted = format_for_sft(sample, format_type)
        correct_samples.append(formatted)

    # Balance dataset
    target_correct = int(len(error_samples) * balance_ratio / (1 - balance_ratio))
    if target_correct < len(correct_samples):
        random.shuffle(correct_samples)
        correct_samples = correct_samples[:target_correct]
        print(f"  Balanced to {len(correct_samples)} correct samples")

    # Combine and shuffle
    all_samples = error_samples + correct_samples
    random.shuffle(all_samples)

    # Split into train/eval
    split_idx = int(len(all_samples) * (1 - eval_ratio))
    train_samples = all_samples[:split_idx]
    eval_samples = all_samples[split_idx:]

    print(f"\nDataset splits:")
    print(f"  Train: {len(train_samples)}")
    print(f"  Eval: {len(eval_samples)}")

    # Write training data
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        for sample in train_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    print(f"\nSaved training data to {output_path}")

    # Write eval data
    eval_path = output_path.with_name(output_path.stem + "_eval" + output_path.suffix)
    with open(eval_path, 'w') as f:
        for sample in eval_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    print(f"Saved eval data to {eval_path}")

    # Print statistics
    print("\n" + "=" * 50)
    print("Dataset Statistics")
    print("=" * 50)

    error_type_counts = {}
    for sample in error_samples:
        for et in sample['metadata'].get('error_types', []):
            error_type_counts[et] = error_type_counts.get(et, 0) + 1

    print("\nError Type Distribution:")
    for et, count in sorted(error_type_counts.items(), key=lambda x: -x[1])[:10]:
        pct = count / len(error_samples) * 100
        print(f"  {et}: {count} ({pct:.1f}%)")

    return train_samples, eval_samples


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Build detector training data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage with Phase 0 output
    python finetuning/scripts/build_detector_data.py \\
        --error-cases finetuning/data/error_cases.jsonl \\
        --correct-cases finetuning/data/correct_cases.jsonl \\
        --output finetuning/data/detector_train.jsonl

    # With different format
    python finetuning/scripts/build_detector_data.py \\
        --error-cases finetuning/data/error_cases.jsonl \\
        --correct-cases finetuning/data/correct_cases.jsonl \\
        --output finetuning/data/detector_train.jsonl \\
        --format chat
        """
    )

    parser.add_argument("--error-cases", type=str, required=True,
                        help="Path to error_cases.jsonl from Phase 0")
    parser.add_argument("--correct-cases", type=str, default=None,
                        help="Path to correct_cases.jsonl from Phase 0")
    parser.add_argument("--output", type=str,
                        default="finetuning/data/detector_train.jsonl",
                        help="Output file path")
    parser.add_argument("--eval-ratio", type=float, default=0.1,
                        help="Ratio of samples for evaluation")
    parser.add_argument("--balance-ratio", type=float, default=0.3,
                        help="Target ratio of correct samples")
    parser.add_argument("--format", type=str, default="alpaca",
                        choices=["alpaca", "chat", "sharegpt"],
                        help="Output format")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    # Load data
    print(f"Loading error cases from {args.error_cases}...")
    error_cases = load_error_cases(args.error_cases)

    if args.correct_cases and Path(args.correct_cases).exists():
        print(f"Loading correct cases from {args.correct_cases}...")
        correct_cases = load_correct_cases(args.correct_cases)
    else:
        print("No correct cases file provided, using empty list")
        correct_cases = []

    # Build dataset
    build_detector_dataset(
        error_cases=error_cases,
        correct_cases=correct_cases,
        output_file=args.output,
        eval_ratio=args.eval_ratio,
        balance_ratio=args.balance_ratio,
        format_type=args.format,
        seed=args.seed,
    )

    print("\n" + "=" * 50)
    print("Phase 1 Complete!")
    print(f"Next step: Run Phase 2 to train the detector")
    print(f"  python finetuning/scripts/train_detector.py \\")
    print(f"      --config finetuning/configs/detector_lora.yaml \\")
    print(f"      --data {args.output}")
    print("=" * 50)


if __name__ == "__main__":
    main()
