"""
Data Loader for DSPy Optimization

Loads training data from SQL-R1 parquet files and converts to DSPy Examples.
"""

import dspy
import pandas as pd
import numpy as np
import re
from typing import List, Tuple, Optional
from pathlib import Path


def extract_schema_from_prompt(prompt_content: str) -> str:
    """
    Extract Database Schema section from a full prompt string.

    Args:
        prompt_content: Full prompt containing schema definition

    Returns:
        Extracted schema string (CREATE TABLE statements)
    """
    # Try multiple patterns to extract schema
    patterns = [
        r'Database Schema:\s*(CREATE TABLE.*?)(?=External Knowledge|SQL Complexity|For example:|$)',
        r'(CREATE TABLE[^;]+;(?:\s*CREATE TABLE[^;]+;)*)',
    ]

    for pattern in patterns:
        match = re.search(pattern, prompt_content, re.DOTALL | re.IGNORECASE)
        if match:
            schema = match.group(1).strip()
            if schema:
                return schema

    return ""


def extract_question_from_prompt(prompt_content: str) -> str:
    """
    Extract the actual question from prompt (after the schema/example).

    Args:
        prompt_content: Full prompt content

    Returns:
        Extracted question string
    """
    # Look for question after the example block
    patterns = [
        r'<\|im_start\|>user\s*\n(.+?)\s*<\|im_end\|>',
        r'\n\n([^<\n][^\n]+\?)\s*$',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, prompt_content, re.DOTALL)
        if matches:
            # Take the last match (actual question, not example)
            return matches[-1].strip()

    return ""


def load_training_data(
    parquet_path: str = 'data/train.parquet',
    complexity_filter: Optional[str] = None,
    ability_filter: Optional[str] = None,
    max_samples: Optional[int] = None,
    include_cot: bool = True
) -> List[dspy.Example]:
    """
    Load training data from parquet file and convert to DSPy Examples.

    Args:
        parquet_path: Path to the parquet file
        complexity_filter: Filter by complexity ('Simple', 'Moderate', 'Complex')
        ability_filter: Filter by ability type ('logic', 'aggregation', etc.)
        max_samples: Maximum number of samples to load
        include_cot: Whether to include Chain-of-Thought in examples

    Returns:
        List of DSPy Example objects
    """
    df = pd.read_parquet(parquet_path)

    # Apply filters
    if complexity_filter:
        df = df[df['sql_complexity'] == complexity_filter]
    if ability_filter:
        df = df[df['ability'] == ability_filter]
    if max_samples:
        df = df.head(max_samples)

    examples = []
    for _, row in df.iterrows():
        # Extract schema from prompt field
        prompt_content = ""
        if isinstance(row['prompt'], (list, np.ndarray)) and len(row['prompt']) > 0:
            prompt_content = row['prompt'][0].get('content', '')
        elif isinstance(row['prompt'], str):
            prompt_content = row['prompt']

        schema = extract_schema_from_prompt(prompt_content)

        # Build example
        example_kwargs = {
            'db_id': row['db_id'],
            'schema': schema,
            'question': row['question'],
            'sql': row['sql'],
            'complexity': row['sql_complexity'],
            'ability': row.get('ability', ''),
            'external_knowledge': row.get('external_knowledge', ''),
        }

        if include_cot:
            example_kwargs['cot'] = row.get('cot', '')

        example = dspy.Example(**example_kwargs).with_inputs('schema', 'question')
        examples.append(example)

    return examples


def load_by_complexity(
    parquet_path: str = 'data/train.parquet',
    samples_per_level: int = 100
) -> dict:
    """
    Load training data grouped by complexity level.

    Args:
        parquet_path: Path to the parquet file
        samples_per_level: Number of samples per complexity level

    Returns:
        Dict with keys 'Simple', 'Moderate', 'Complex' containing example lists
    """
    result = {}
    for complexity in ['Simple', 'Moderate', 'Complex']:
        result[complexity] = load_training_data(
            parquet_path=parquet_path,
            complexity_filter=complexity,
            max_samples=samples_per_level
        )
    return result


def split_train_dev(
    examples: List[dspy.Example],
    dev_ratio: float = 0.1,
    shuffle: bool = True,
    seed: int = 42
) -> Tuple[List[dspy.Example], List[dspy.Example]]:
    """
    Split examples into training and development sets.

    Args:
        examples: List of DSPy Examples
        dev_ratio: Fraction of data to use for development
        shuffle: Whether to shuffle before splitting
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_examples, dev_examples)
    """
    if shuffle:
        import random
        random.seed(seed)
        examples = examples.copy()
        random.shuffle(examples)

    split_idx = int(len(examples) * (1 - dev_ratio))
    return examples[:split_idx], examples[split_idx:]


def create_mutation_examples(
    parquet_path: str = 'data/train.parquet',
    max_samples: int = 500
) -> List[dspy.Example]:
    """
    Create examples specifically for mutation training.

    These examples include additional fields useful for mutation:
    - skeleton: SQL structure skeleton
    - mutation_target: Which clause to focus on

    Args:
        parquet_path: Path to the parquet file
        max_samples: Maximum number of samples

    Returns:
        List of DSPy Examples with mutation-specific fields
    """
    def extract_skeleton(sql: str) -> str:
        """Simple skeleton extraction"""
        sql_upper = sql.upper()
        parts = []
        if 'SELECT' in sql_upper:
            if 'DISTINCT' in sql_upper:
                parts.append("SELECT DISTINCT [COLUMNS]")
            else:
                parts.append("SELECT [COLUMNS]")
        if 'FROM' in sql_upper:
            parts.append("FROM [TABLES]")
        if 'JOIN' in sql_upper:
            parts.append("JOIN [TABLE] ON [CONDITION]")
        if 'WHERE' in sql_upper:
            parts.append("WHERE [CONDITIONS]")
        if 'GROUP BY' in sql_upper:
            parts.append("GROUP BY [COLUMNS]")
        if 'HAVING' in sql_upper:
            parts.append("HAVING [CONDITIONS]")
        if 'ORDER BY' in sql_upper:
            parts.append("ORDER BY [COLUMNS]")
        if 'LIMIT' in sql_upper:
            parts.append("LIMIT [N]")
        return " ".join(parts)

    base_examples = load_training_data(parquet_path, max_samples=max_samples)

    mutation_examples = []
    for ex in base_examples:
        skeleton = extract_skeleton(ex.sql)

        # Determine likely mutation targets based on skeleton
        targets = []
        if 'JOIN' in skeleton:
            targets.append('JOIN')
        if 'WHERE' in skeleton:
            targets.append('WHERE')
        if 'GROUP BY' in skeleton:
            targets.append('GROUP_BY')
        if any(agg in ex.sql.upper() for agg in ['COUNT(', 'SUM(', 'AVG(', 'MAX(', 'MIN(']):
            targets.append('AGGREGATION')
        if not targets:
            targets.append('SELECT')

        mut_example = dspy.Example(
            db_id=ex.db_id,
            schema=ex.schema,
            question=ex.question,
            sql=ex.sql,
            complexity=ex.complexity,
            skeleton=skeleton,
            mutation_targets=targets
        ).with_inputs('schema', 'question', 'skeleton')

        mutation_examples.append(mut_example)

    return mutation_examples
