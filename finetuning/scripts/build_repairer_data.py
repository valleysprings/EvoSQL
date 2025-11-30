#!/usr/bin/env python3
"""
Phase 3: Build Training Data for SQL Repairer

This script takes error cases and builds training data for the repairer:
1. Loads error cases with clause-level error labels
2. Formats them into (question, error_sql, error_report, gold_sql) tuples
3. Outputs training data for GRPO/SFT training

Usage:
    python finetuning/scripts/build_repairer_data.py \
        --error-cases finetuning/data/error_cases.jsonl \
        --output finetuning/data/repairer_train.jsonl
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


# Repairer prompt template
REPAIRER_SYSTEM_PROMPT = """You are a SQL repair expert. Given a SQL query with detected errors, generate the corrected SQL.

Focus on:
1. Fix only the identified errors
2. Keep the rest of the query unchanged
3. Ensure the repaired SQL is syntactically correct"""

REPAIRER_USER_TEMPLATE = """Question: {question}

Database Schema:
{schema}

Original SQL with errors:
```sql
{error_sql}
```

Detected Errors:
{error_report}

Please provide the corrected SQL query."""


@dataclass
class RepairerTrainingSample:
    """A single training sample for the repairer."""
    prompt: str  # Full prompt including question, schema, error SQL, error report
    completion: str  # Gold SQL
    metadata: Dict


def format_error_report(clause_errors: List[Dict]) -> str:
    """Format clause errors into a readable report."""
    if not clause_errors:
        return "- SQL structure differs from expected output"

    lines = []
    for i, err in enumerate(clause_errors, 1):
        clause = err.get('clause', 'UNKNOWN')
        error_type = err.get('error_type', 'UNKNOWN')
        description = err.get('description', '')
        original = err.get('original', '')
        suggested = err.get('suggested', '')

        line = f"{i}. [{clause}] {error_type}"
        if description:
            line += f"\n   Description: {description}"
        if original:
            line += f"\n   Original: {original}"
        if suggested:
            line += f"\n   Suggested: {suggested}"
        lines.append(line)

    return "\n".join(lines)


def build_repairer_sample(
    question: str,
    schema: str,
    error_sql: str,
    gold_sql: str,
    clause_errors: List[Dict],
    error_type: str = "",
) -> RepairerTrainingSample:
    """Build a single repairer training sample."""

    # Format error report
    error_report = format_error_report(clause_errors)
    if not error_report and error_type:
        error_report = f"- {error_type}: SQL does not produce expected results"

    # Build prompt
    user_input = REPAIRER_USER_TEMPLATE.format(
        question=question,
        schema=schema if schema else "(Schema not available)",
        error_sql=error_sql,
        error_report=error_report,
    )

    # Full prompt
    full_prompt = f"{REPAIRER_SYSTEM_PROMPT}\n\n{user_input}"

    # Completion is the gold SQL wrapped in code block
    completion = f"```sql\n{gold_sql}\n```"

    return RepairerTrainingSample(
        prompt=full_prompt,
        completion=completion,
        metadata={
            "error_sql": error_sql,
            "gold_sql": gold_sql,
            "error_type": error_type,
            "num_errors": len(clause_errors),
            "error_clauses": [e.get('clause', '') for e in clause_errors],
        }
    )


def format_for_training(sample: RepairerTrainingSample, format_type: str = "prompt_completion") -> Dict:
    """Format sample for training."""

    if format_type == "prompt_completion":
        # Simple prompt-completion format for GRPO
        return {
            "prompt": sample.prompt,
            "completion": sample.completion,
            "metadata": sample.metadata,
        }
    elif format_type == "alpaca":
        return {
            "instruction": REPAIRER_SYSTEM_PROMPT,
            "input": sample.prompt.replace(REPAIRER_SYSTEM_PROMPT + "\n\n", ""),
            "output": sample.completion,
            "metadata": sample.metadata,
        }
    elif format_type == "chat":
        return {
            "messages": [
                {"role": "system", "content": REPAIRER_SYSTEM_PROMPT},
                {"role": "user", "content": sample.prompt.replace(REPAIRER_SYSTEM_PROMPT + "\n\n", "")},
                {"role": "assistant", "content": sample.completion},
            ],
            "metadata": sample.metadata,
        }
    elif format_type == "verl":
        # veRL GRPO format
        return {
            "data_source": "sql_repair",
            "prompt": [{
                "role": "user",
                "content": sample.prompt,
            }],
            "reward_model": {
                "style": "sql_execution",
                "ground_truth": sample.metadata["gold_sql"],
            },
            "extra_info": sample.metadata,
        }
    else:
        raise ValueError(f"Unknown format type: {format_type}")


def build_repairer_dataset(
    error_cases: List[Dict],
    output_file: str,
    eval_ratio: float = 0.1,
    format_type: str = "prompt_completion",
    seed: int = 42,
):
    """
    Build the repairer training dataset.

    Args:
        error_cases: List of error cases from Phase 0
        output_file: Output JSONL file path
        eval_ratio: Ratio of samples for evaluation
        format_type: Output format
        seed: Random seed
    """
    random.seed(seed)

    print(f"\nBuilding repairer training data...")
    print(f"  Error cases: {len(error_cases)}")

    # Build samples
    samples = []
    for case in tqdm(error_cases, desc="Processing error cases"):
        # Skip empty predictions
        if not case.get('pred_sql', '').strip():
            continue

        sample = build_repairer_sample(
            question=case.get('question', ''),
            schema=case.get('schema', ''),
            error_sql=case.get('pred_sql', ''),
            gold_sql=case.get('gold_sql', ''),
            clause_errors=case.get('clause_errors', []),
            error_type=case.get('error_type', ''),
        )
        formatted = format_for_training(sample, format_type)
        samples.append(formatted)

    print(f"  Built {len(samples)} training samples")

    # Shuffle
    random.shuffle(samples)

    # Split into train/eval
    split_idx = int(len(samples) * (1 - eval_ratio))
    train_samples = samples[:split_idx]
    eval_samples = samples[split_idx:]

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

    error_clause_counts = {}
    for sample in samples:
        for clause in sample['metadata'].get('error_clauses', []):
            error_clause_counts[clause] = error_clause_counts.get(clause, 0) + 1

    print("\nError Clause Distribution:")
    for clause, count in sorted(error_clause_counts.items(), key=lambda x: -x[1]):
        pct = count / len(samples) * 100
        print(f"  {clause}: {count} ({pct:.1f}%)")

    return train_samples, eval_samples


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: Build repairer training data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage
    python finetuning/scripts/build_repairer_data.py \\
        --error-cases finetuning/data/error_cases.jsonl \\
        --output finetuning/data/repairer_train.jsonl

    # For veRL GRPO training
    python finetuning/scripts/build_repairer_data.py \\
        --error-cases finetuning/data/error_cases.jsonl \\
        --output finetuning/data/repairer_train.jsonl \\
        --format verl
        """
    )

    parser.add_argument("--error-cases", type=str, required=True,
                        help="Path to error_cases.jsonl from Phase 0")
    parser.add_argument("--output", type=str,
                        default="finetuning/data/repairer_train.jsonl",
                        help="Output file path")
    parser.add_argument("--eval-ratio", type=float, default=0.1,
                        help="Ratio of samples for evaluation")
    parser.add_argument("--format", type=str, default="prompt_completion",
                        choices=["prompt_completion", "alpaca", "chat", "verl"],
                        help="Output format")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    # Load error cases
    print(f"Loading error cases from {args.error_cases}...")
    error_cases = []
    with open(args.error_cases, 'r') as f:
        for line in f:
            error_cases.append(json.loads(line))

    # Build dataset
    build_repairer_dataset(
        error_cases=error_cases,
        output_file=args.output,
        eval_ratio=args.eval_ratio,
        format_type=args.format,
        seed=args.seed,
    )

    print("\n" + "=" * 50)
    print("Phase 3 Complete!")
    print("Next step: Run Phase 4 to train the repairer with GRPO")
    print(f"  python finetuning/scripts/train_repairer.py \\")
    print(f"      --config finetuning/configs/repairer_grpo.yaml \\")
    print(f"      --data {args.output}")
    print("=" * 50)


if __name__ == "__main__":
    main()
