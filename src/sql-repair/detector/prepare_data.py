#!/usr/bin/env python3
"""
Prepare training data for SQL Critic.

Converts raw critic data (from checkpoint extraction) to training format.
Supports LlamaFactory sharegpt format for SFT training.

KEY CHANGE (Rationalization / STaR):
- Uses correct_score and correct_target (derived from gold SQL) instead of original model predictions
- Generates reasoning based on gold SQL comparison, not model's potentially wrong reasoning

Usage:
    python src/sql-repair/detector/prepare_data.py \
        --input data/critic-data/full/v3/synsql/origin/qwen3-4b/critic_training.jsonl \
        --output data/critic-train/qwen3-4b \
        --format llamafactory
"""

import os
import json
import argparse
import random
from pathlib import Path
from typing import List, Dict, Any


# =============================================================================
# Critic Prompt Template
# =============================================================================

CRITIC_SYSTEM_PROMPT = """You are a SQL quality evaluator. Analyze the given SQL query and provide:
1. Scores (1-10) for: syntax, schema, logic, completeness
2. The clause that needs improvement (TARGET): SELECT, FROM, WHERE, JOIN, GROUP_BY, HAVING, ORDER_BY, LIMIT, AGGREGATION, DISTINCT, SUBQUERY, or NONE if correct

Output JSON format:
{"scores": {"syntax": N, "schema": N, "logic": N, "completeness": N}, "target": "CLAUSE", "reasoning": "..."}"""


# =============================================================================
# Data Formatting
# =============================================================================

def format_user_prompt(entry: Dict) -> str:
    """Format user prompt from entry."""
    question = entry.get('question', '')
    pred_sql = entry.get('pred_sql', '')
    exec_result = entry.get('exec_result', '')

    prompt = f"""Question: {question}

SQL Query:
```sql
{pred_sql}
```"""

    if exec_result:
        prompt += f"\n\nExecution Result: {exec_result[:200]}"

    return prompt


def generate_rationalized_reasoning(entry: Dict) -> str:
    """
    Generate reasoning based on gold SQL comparison (Rationalization).

    This is the key difference from the original approach:
    - Original: Used model's potentially wrong reasoning
    - New: Generate reasoning based on actual errors detected by comparing with gold SQL
    """
    matches_gold = entry.get('matches_gold', False)
    valid = entry.get('valid', True)
    syntax_valid = entry.get('syntax_valid', True)
    correct_target = entry.get('correct_target', 'NONE')
    error_analysis = entry.get('error_analysis', {})
    errors = error_analysis.get('errors', [])

    # Case 1: Correct answer
    if matches_gold:
        return "The SQL query correctly answers the question. All clauses are properly constructed."

    # Case 2: Syntax error
    if not syntax_valid:
        error_msg = entry.get('error_msg', 'syntax error')
        return f"SQL has syntax error: {error_msg}. The query cannot be executed."

    # Case 3: Execution error (valid syntax but runtime error)
    if not valid:
        error_msg = entry.get('error_msg', 'execution error')
        return f"SQL execution failed: {error_msg}. Check table/column references."

    # Case 4: Wrong result - generate reasoning based on error analysis
    reasoning_parts = []

    # Use error analysis if available
    if errors:
        for err in errors[:3]:  # Limit to top 3 errors
            clause = err.get('clause', 'UNKNOWN')
            error_type = err.get('error_type', 'error')
            description = err.get('description', '')
            if description:
                reasoning_parts.append(f"{clause}: {description}")

    # If no detailed errors, generate based on correct_target
    if not reasoning_parts:
        target_explanations = {
            'WHERE': "The WHERE clause is missing or has incorrect filtering conditions.",
            'JOIN': "The JOIN clause has incorrect table relationships or missing joins.",
            'SELECT': "The SELECT clause is missing required columns or has wrong aggregations.",
            'GROUP_BY': "The GROUP BY clause is missing or groups by wrong columns.",
            'FROM': "The FROM clause references wrong tables.",
            'HAVING': "The HAVING clause has incorrect aggregate filtering.",
            'ORDER_BY': "The ORDER BY clause has wrong sorting.",
            'LIMIT': "The LIMIT clause has incorrect value.",
            'AGGREGATION': "Aggregation functions (COUNT, SUM, AVG, etc.) are used incorrectly.",
            'DISTINCT': "DISTINCT keyword is missing or incorrectly used.",
            'SUBQUERY': "Subquery logic is incorrect.",
            'GENERAL': "The query has logical issues that don't fit a specific clause.",
        }
        reasoning_parts.append(target_explanations.get(correct_target, "Query has logical errors."))

    # Add result comparison hint
    exec_result = entry.get('exec_result', '')
    gold_result = entry.get('gold_result', '')
    if exec_result and gold_result and exec_result != gold_result:
        reasoning_parts.append("Query produces different results than expected.")

    return " ".join(reasoning_parts)


def format_assistant_response(entry: Dict) -> str:
    """
    Format assistant response using rationalized labels (from LLM + gold SQL).

    Priority order:
    1. Use rationalized_* fields if available (from generate_rationalization.py)
    2. Fall back to rule-based generation

    STaR-style: The rationalization was generated by having an LLM
    compare pred_sql with gold_sql and explain the error.
    """
    # Priority 1: Use LLM-generated rationalized data if available
    if 'rationalized_scores' in entry:
        scores = entry['rationalized_scores']
        target = entry.get('rationalized_target', 'NONE')
        reasoning = entry.get('rationalized_reasoning', '')

        response = {
            'scores': scores,
            'target': target if target else 'NONE',
            'reasoning': reasoning
        }
        return json.dumps(response, ensure_ascii=False)

    # Priority 2: Fall back to rule-based generation
    # (for entries without LLM rationalization)
    scores = {'syntax': 10, 'schema': 10, 'logic': 10, 'completeness': 10}
    correct_target = entry.get('correct_target', 'NONE')

    if entry.get('matches_gold', False):
        # Correct answer
        reasoning = "The SQL query correctly answers the question."
    elif not entry.get('syntax_valid', True):
        # Syntax error
        scores = {'syntax': 2, 'schema': 5, 'logic': 5, 'completeness': 5}
        reasoning = f"SQL has syntax error: {entry.get('error_msg', 'unknown')}"
    elif not entry.get('valid', True):
        # Execution error
        scores = {'syntax': 8, 'schema': 4, 'logic': 5, 'completeness': 5}
        reasoning = f"SQL execution failed: {entry.get('error_msg', 'unknown')}"
    else:
        # Wrong result - use rule-based reasoning
        scores = {'syntax': 10, 'schema': 8, 'logic': 5, 'completeness': 6}
        reasoning = generate_rationalized_reasoning(entry)

    response = {
        'scores': scores,
        'target': correct_target if correct_target else 'NONE',
        'reasoning': reasoning
    }

    return json.dumps(response, ensure_ascii=False)


# =============================================================================
# LlamaFactory Format
# =============================================================================

def convert_to_llamafactory(entries: List[Dict]) -> List[Dict]:
    """Convert entries to LlamaFactory sharegpt format."""
    converted = []

    for entry in entries:
        item = {
            "conversations": [
                {"from": "system", "value": CRITIC_SYSTEM_PROMPT},
                {"from": "human", "value": format_user_prompt(entry)},
                {"from": "gpt", "value": format_assistant_response(entry)}
            ]
        }
        converted.append(item)

    return converted


def save_llamafactory_format(train_data: List[Dict], val_data: List[Dict], output_dir: Path):
    """Save data in LlamaFactory format."""
    lf_dir = output_dir / "llamafactory"
    lf_dir.mkdir(parents=True, exist_ok=True)

    # Save train/val
    train_file = lf_dir / "train.json"
    val_file = lf_dir / "val.json"

    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)

    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    # Create dataset_info.json
    dataset_info = {
        "critic_train": {
            "file_name": str(train_file.absolute()),
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"}
        },
        "critic_val": {
            "file_name": str(val_file.absolute()),
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"}
        }
    }

    info_file = lf_dir / "dataset_info.json"
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)

    print(f"Saved LlamaFactory format to {lf_dir}/")
    print(f"  Train: {len(train_data)} examples")
    print(f"  Val: {len(val_data)} examples")


# =============================================================================
# RL Format (for veRL)
# =============================================================================

def convert_to_rl(entries: List[Dict]) -> List[Dict]:
    """Convert entries to RL format for veRL."""
    converted = []

    for entry in entries:
        item = {
            "prompt": f"<|im_start|>system\n{CRITIC_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{format_user_prompt(entry)}<|im_end|>\n<|im_start|>assistant\n",
            "gold_target": entry.get('next_target', 'NONE'),
            "gold_score": entry.get('confidence', 5),
            "matches_gold": entry.get('matches_gold', False),
        }
        converted.append(item)

    return converted


def save_rl_format(train_data: List[Dict], val_data: List[Dict], output_dir: Path):
    """Save data in RL format."""
    rl_dir = output_dir / "rl"
    rl_dir.mkdir(parents=True, exist_ok=True)

    train_file = rl_dir / "train.jsonl"
    val_file = rl_dir / "val.jsonl"

    with open(train_file, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    with open(val_file, 'w', encoding='utf-8') as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"Saved RL format to {rl_dir}/")
    print(f"  Train: {len(train_data)} examples")
    print(f"  Val: {len(val_data)} examples")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Prepare SQL Critic training data")
    parser.add_argument('--input', type=str, required=True,
                       help='Input JSONL file (from build_critic_data.py)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--format', type=str, choices=['llamafactory', 'rl', 'all'],
                       default='all', help='Output format')
    parser.add_argument('--val-ratio', type=float, default=0.1,
                       help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()
    random.seed(args.seed)

    # Load data
    print(f"Loading data from {args.input}...")
    entries = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entries.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    print(f"Loaded {len(entries)} entries")

    # Shuffle and split
    random.shuffle(entries)
    val_size = int(len(entries) * args.val_ratio)
    val_entries = entries[:val_size]
    train_entries = entries[val_size:]

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert and save
    if args.format in ['llamafactory', 'all']:
        train_lf = convert_to_llamafactory(train_entries)
        val_lf = convert_to_llamafactory(val_entries)
        save_llamafactory_format(train_lf, val_lf, output_dir)

    if args.format in ['rl', 'all']:
        train_rl = convert_to_rl(train_entries)
        val_rl = convert_to_rl(val_entries)
        save_rl_format(train_rl, val_rl, output_dir)

    print(f"\nDone! Output saved to {output_dir}/")


if __name__ == '__main__':
    main()
