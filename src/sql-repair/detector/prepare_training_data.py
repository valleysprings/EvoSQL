#!/usr/bin/env python3
"""
Prepare Training Data for SQL Critic/Detector.

Converts critic_training.jsonl to formats suitable for:
1. SFT with STaR reasoning (LlamaFactory format)
2. RL with GRPO (veRL format)

Output format (JSON):
{
    "scores": {
        "syntax": 10,
        "schema": 10,
        "logic": 4,
        "completeness": 6,
        "confidence": 4
    },
    "target": "WHERE",
    "reasoning": "The SQL query has correct syntax and schema usage, but the WHERE clause
                  is missing the condition for filtering by date. The gold SQL includes
                  'WHERE date > ...' which is absent in the predicted SQL."
}

Usage:
    # Generate SFT data (LlamaFactory format)
    python src/sql-repair/detector/prepare_training_data.py \
        --input data/critic-data/full/v3/synsql/origin/qwen3-4b/critic_training.jsonl \
        --output data/critic-train/sft/qwen3-4b \
        --format sft

    # Generate RL data (veRL format)
    python src/sql-repair/detector/prepare_training_data.py \
        --input data/critic-data/full/v3/synsql/origin/qwen3-4b/critic_training.jsonl \
        --output data/critic-train/rl/qwen3-4b \
        --format rl
"""

import os
import sys
import json
import argparse
import random
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import Counter

# Rubric for scoring
SCORING_RUBRIC = """## SQL评估评分标准 (1-10分)

### syntax (语法正确性)
- 10: SQL语法完全正确
- 5-9: 有小的语法问题但可执行
- 1-4: 有严重语法错误

### schema (模式匹配)
- 10: 所有表名、列名完全正确
- 5-9: 大部分正确，有小错误
- 1-4: 表名或列名有严重错误

### logic (逻辑正确性)
- 10: 逻辑完全正确，能得到正确结果
- 5-9: 逻辑大部分正确，结果可能有偏差
- 1-4: 逻辑有明显错误

### completeness (完整性)
- 10: 完全满足问题要求
- 5-9: 基本满足，可能缺少部分内容
- 1-4: 缺少关键部分

### confidence (综合置信度)
- 取所有指标的最小值"""

CLAUSE_TYPES = ["SELECT", "FROM", "WHERE", "JOIN", "GROUP_BY", "HAVING", "ORDER_BY", "LIMIT", "NONE", "GENERAL"]


def generate_reasoning(entry: Dict) -> str:
    """Generate reasoning for why the SQL is wrong."""
    original_scores = entry.get('original_scores', {})
    correct_score = entry.get('correct_score', 5)
    correct_target = entry.get('correct_target', 'GENERAL')
    matches_gold = entry.get('matches_gold', False)

    # Find which dimensions are problematic
    problems = []
    for dim, score in original_scores.items():
        if dim == 'confidence':
            continue
        if score >= 8 and correct_score < 5:
            problems.append(f"{dim}评分过高({score})，实际应该更低")

    # Generate reasoning based on target
    target_reasons = {
        'WHERE': "WHERE子句缺少必要的过滤条件，或条件逻辑有误",
        'JOIN': "JOIN操作缺失或JOIN条件不正确，导致表关联错误",
        'SELECT': "SELECT列表选择了错误的列，或缺少必要的列",
        'GROUP_BY': "GROUP BY分组不正确，或缺少聚合函数",
        'FROM': "FROM子句引用了错误的表，或缺少必要的表",
        'HAVING': "HAVING条件有误，或应该使用WHERE而非HAVING",
        'ORDER_BY': "ORDER BY排序不正确，或缺少必要的排序",
        'LIMIT': "LIMIT限制不正确",
        'NONE': "SQL查询整体正确，无需修改",
        'GENERAL': "SQL存在多处问题，需要整体重写",
    }

    reasoning_parts = []

    # Part 1: Execution result analysis
    exec_result = entry.get('exec_result', '')
    gold_result = entry.get('gold_result', '')
    if exec_result and gold_result:
        if exec_result != gold_result:
            reasoning_parts.append(f"执行结果与预期不符。")

    # Part 2: Score analysis
    if problems:
        reasoning_parts.append("原始评分存在问题：" + "；".join(problems[:2]) + "。")

    # Part 3: Target-specific reasoning
    if correct_target in target_reasons:
        reasoning_parts.append(target_reasons[correct_target] + "。")

    # Part 4: Specific error details from error_analysis
    error_analysis = entry.get('error_analysis', {})
    if error_analysis and error_analysis.get('errors'):
        errors = error_analysis['errors'][:2]
        for err in errors:
            clause = err.get('clause', '')
            desc = err.get('description', '')
            if clause and desc:
                reasoning_parts.append(f"{clause}错误: {desc[:100]}。")

    if not reasoning_parts:
        reasoning_parts.append("SQL查询结果与预期不符，需要检查逻辑。")

    return " ".join(reasoning_parts)


def infer_correct_scores(entry: Dict) -> Dict[str, int]:
    """Infer correct scores based on execution results."""
    correct_score = entry.get('correct_score', 5)
    original_scores = entry.get('original_scores', {})
    correct_target = entry.get('correct_target', 'GENERAL')

    # Start with original scores and adjust
    new_scores = {
        'syntax': original_scores.get('syntax', 10),
        'schema': original_scores.get('schema', 10),
        'logic': correct_score,  # Main adjustment based on correctness
        'completeness': min(original_scores.get('completeness', 10), correct_score + 2),
    }

    # Adjust based on target
    if correct_target == 'WHERE':
        new_scores['logic'] = min(new_scores['logic'], correct_score)
    elif correct_target == 'JOIN':
        new_scores['schema'] = min(new_scores['schema'], correct_score + 1)
        new_scores['logic'] = min(new_scores['logic'], correct_score)
    elif correct_target == 'SELECT':
        new_scores['completeness'] = min(new_scores['completeness'], correct_score)
    elif correct_target == 'GENERAL':
        # Multiple issues
        for key in new_scores:
            new_scores[key] = min(new_scores[key], correct_score + 1)

    # Confidence is min of all
    new_scores['confidence'] = min(new_scores.values())

    return new_scores


def format_sft_example(entry: Dict, include_gold: bool = False) -> Dict:
    """Format a single example for SFT training (LlamaFactory format)."""
    question = entry.get('question', '')
    pred_sql = entry.get('pred_sql', '')
    exec_result = entry.get('exec_result', '(no result)')
    skeleton = entry.get('skeleton', '')

    # Generate correct output
    correct_scores = infer_correct_scores(entry)
    correct_target = entry.get('correct_target', 'GENERAL')
    reasoning = generate_reasoning(entry)

    # System prompt
    system = f"""你是一个SQL评估专家。请分析给定的SQL查询，评估其正确性。

{SCORING_RUBRIC}

请以JSON格式输出评估结果，包含：
1. scores: 各维度评分
2. target: 需要修改的子句 ({', '.join(CLAUSE_TYPES)})
3. reasoning: 评估理由"""

    # User input
    user = f"""请评估以下SQL查询：

**问题**: {question}

**SQL查询**:
```sql
{pred_sql}
```

**执行结果**: {exec_result[:500] if exec_result else '(无结果)'}"""

    if skeleton:
        user += f"\n\n**SQL骨架**: {skeleton}"

    # Assistant output (JSON format)
    output = {
        "scores": correct_scores,
        "target": correct_target,
        "reasoning": reasoning
    }

    assistant = json.dumps(output, ensure_ascii=False, indent=2)

    return {
        "system": system,
        "instruction": user,
        "output": assistant,
        # Keep metadata for debugging
        "_original_confidence": entry.get('original_confidence'),
        "_original_target": entry.get('original_next_target'),
        "_matches_gold": entry.get('matches_gold'),
    }


def format_rl_example(entry: Dict) -> Dict:
    """Format a single example for RL training (veRL format)."""
    question = entry.get('question', '')
    pred_sql = entry.get('pred_sql', '')
    exec_result = entry.get('exec_result', '(no result)')
    skeleton = entry.get('skeleton', '')

    # For RL, we provide the prompt and the ground truth for reward calculation
    system = f"""你是一个SQL评估专家。请分析给定的SQL查询，评估其正确性并以JSON格式输出。

输出格式:
{{
  "scores": {{"syntax": N, "schema": N, "logic": N, "completeness": N, "confidence": N}},
  "target": "子句类型",
  "reasoning": "评估理由"
}}

可选的target: {', '.join(CLAUSE_TYPES)}"""

    prompt = f"""{system}

问题: {question}

SQL查询:
{pred_sql}

执行结果: {exec_result[:500] if exec_result else '(无结果)'}

请评估:"""

    # Ground truth for reward calculation
    correct_target = entry.get('correct_target', 'GENERAL')
    correct_score = entry.get('correct_score', 5)

    return {
        "prompt": prompt,
        # Ground truth for reward
        "gold_target": correct_target,
        "gold_score": correct_score,
        "matches_gold": entry.get('matches_gold', False),
        # Metadata
        "question": question,
        "pred_sql": pred_sql,
        "gold_sql": entry.get('gold_sql', ''),
    }


def prepare_sft_data(data: List[Dict], output_dir: Path, val_split: float = 0.1):
    """Prepare SFT data in LlamaFactory format."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Shuffle and split
    random.shuffle(data)
    val_size = int(len(data) * val_split)
    val_data = data[:val_size]
    train_data = data[val_size:]

    # Format examples
    train_examples = [format_sft_example(e) for e in train_data]
    val_examples = [format_sft_example(e) for e in val_data]

    # Save in LlamaFactory format (list of conversations)
    def to_llamafactory_format(examples):
        result = []
        for ex in examples:
            result.append({
                "conversations": [
                    {"role": "system", "content": ex["system"]},
                    {"role": "user", "content": ex["instruction"]},
                    {"role": "assistant", "content": ex["output"]},
                ]
            })
        return result

    train_path = output_dir / "train.json"
    val_path = output_dir / "val.json"

    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(to_llamafactory_format(train_examples), f, ensure_ascii=False, indent=2)

    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(to_llamafactory_format(val_examples), f, ensure_ascii=False, indent=2)

    print(f"SFT data saved:")
    print(f"  Train: {train_path} ({len(train_examples)} examples)")
    print(f"  Val: {val_path} ({len(val_examples)} examples)")

    # Also save raw format for debugging
    raw_path = output_dir / "train_raw.jsonl"
    with open(raw_path, 'w', encoding='utf-8') as f:
        for ex in train_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')

    # Print statistics
    target_dist = Counter(e.get('_original_target') for e in train_examples)
    print(f"\n  Original target distribution: {dict(target_dist)}")


def prepare_rl_data(data: List[Dict], output_dir: Path, val_split: float = 0.1):
    """Prepare RL data in veRL format."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Shuffle and split
    random.shuffle(data)
    val_size = int(len(data) * val_split)
    val_data = data[:val_size]
    train_data = data[val_size:]

    # Format examples
    train_examples = [format_rl_example(e) for e in train_data]
    val_examples = [format_rl_example(e) for e in val_data]

    # Save
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"

    with open(train_path, 'w', encoding='utf-8') as f:
        for ex in train_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')

    with open(val_path, 'w', encoding='utf-8') as f:
        for ex in val_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')

    print(f"RL data saved:")
    print(f"  Train: {train_path} ({len(train_examples)} examples)")
    print(f"  Val: {val_path} ({len(val_examples)} examples)")

    # Print statistics
    target_dist = Counter(e['gold_target'] for e in train_examples)
    print(f"\n  Target distribution: {dict(target_dist)}")


def main():
    parser = argparse.ArgumentParser(description="Prepare training data for SQL Critic")
    parser.add_argument('--input', type=str, required=True,
                       help='Input critic_training.jsonl file')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--format', type=str, choices=['sft', 'rl', 'both'], default='both',
                       help='Output format: sft (LlamaFactory), rl (veRL), or both')
    parser.add_argument('--val-split', type=float, default=0.1,
                       help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()
    random.seed(args.seed)

    # Load data
    print(f"Loading data from: {args.input}")
    data = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    print(f"Loaded {len(data)} examples")

    if not data:
        print("Error: No data loaded")
        return

    output_dir = Path(args.output)

    if args.format in ['sft', 'both']:
        print("\n" + "=" * 60)
        print("Preparing SFT data (LlamaFactory format)")
        print("=" * 60)
        prepare_sft_data(data, output_dir / "sft", args.val_split)

    if args.format in ['rl', 'both']:
        print("\n" + "=" * 60)
        print("Preparing RL data (veRL format)")
        print("=" * 60)
        prepare_rl_data(data, output_dir / "rl", args.val_split)

    print("\n" + "=" * 60)
    print("Done!")


if __name__ == '__main__':
    main()
