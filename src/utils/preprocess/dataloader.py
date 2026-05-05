"""
SQL Dataset Loaders for Spider, BIRD, and SynSQL datasets.

Usage:
    from utils.preprocess.dataloader import load_spider, load_bird, load_synsql
"""

import os
import json
import sqlite3
from typing import Optional
from tqdm import tqdm

from utils.preprocess.schema_linking import get_input_seq
from utils.preprocess.schema_cache import ensure_cache


def load_spider(
    split: str = 'dev',
    data_dir: str = 'data/Spider',
    database_path: str = None,
    limit: Optional[int] = None
):
    """Load Spider dataset.

    Args:
        split: Dataset split ('dev' or 'test')
        data_dir: Directory containing Spider dataset
        database_path: Path to database files (default: data_dir/test_database)
        limit: Limit number of samples (for testing)

    Returns:
        List of problem dictionaries with keys:
            - prompt: Input sequence for the model
            - ground_truth: Dict with db_id, sql, question
            - instruction: Empty string (for compatibility)
            - db_id: Database identifier
            - question: Natural language question
            - gold_sql: Ground truth SQL
            - db_path: Path to SQLite database file
    """
    if split == 'dev':
        data_file = os.path.join(data_dir, 'dev.json')
    elif split == 'test':
        data_file = os.path.join(data_dir, 'test.json')
    else:
        raise ValueError(f"Unknown split: {split}")

    if database_path is None:
        database_path = os.path.join(data_dir, 'test_database')

    table_value_cache_path = os.path.join(data_dir, f'spider{split}_db_id2sampled_db_values.json')
    table_info_cache_path = os.path.join(data_dir, f'spider{split}_db_id2db_info.json')

    # Ensure cache exists (generate only if missing)
    ensure_cache(database_path, table_value_cache_path)

    print(f"Loading Spider {split} dataset from: {data_file}")

    with open(data_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    if limit:
        raw_data = raw_data[:limit]

    data = []
    for example in tqdm(raw_data, desc=f"Processing Spider {split}"):
        input_seq_dict = get_input_seq(
            data=example,
            database_path=database_path,
            dataset_name=f'spider-{split}',
            table_value_cache_path=table_value_cache_path,
            table_info_cache_path=table_info_cache_path
        )

        db_id = example['db_id']
        db_path = os.path.join(database_path, db_id, f'{db_id}.sqlite')

        data.append({
            'prompt': input_seq_dict['input_seq'],
            'schema': input_seq_dict['schema'],
            'ground_truth': {
                'db_id': example['db_id'],
                'sql': example['query'],
                'question': input_seq_dict['question'],
                'hint': input_seq_dict['hint'],
            },
            'instruction': '',
            'db_id': example['db_id'],
            'question': input_seq_dict['question'],
            'hint': input_seq_dict['hint'],
            'gold_sql': example['query'],
            'db_path': db_path,
        })

    print(f"Loaded {len(data)} problems from Spider {split}")
    return data


def load_bird(
    split: str = 'dev',
    data_dir: str = 'data/BIRD',
    database_path: str = None,
    limit: Optional[int] = None
):
    """Load BIRD dataset.

    Args:
        split: Dataset split ('dev' or 'train')
        data_dir: Directory containing BIRD dataset
        database_path: Path to database files (default: data_dir/database)
        limit: Limit number of samples (for testing)

    Returns:
        List of problem dictionaries (same format as load_spider)
    """
    if split == 'dev':
        data_file = os.path.join(data_dir, 'dev.json')
    elif split == 'train':
        nested_train_file = os.path.join(data_dir, 'train', 'train.json')
        data_file = nested_train_file if os.path.exists(nested_train_file) else os.path.join(data_dir, 'train.json')
    else:
        raise ValueError(f"Unknown split: {split}")

    if database_path is None:
        if split == 'train' and os.path.exists(os.path.join(data_dir, 'train', 'train_databases')):
            database_path = os.path.join(data_dir, 'train', 'train_databases')
        else:
            database_path = os.path.join(data_dir, 'database')

    if split == 'train':
        table_value_cache_path = os.path.join(data_dir, 'train', 'birdtrain_db_id2sampled_db_values.json')
        nested_table_info = os.path.join(data_dir, 'train', 'train_tables.json')
        table_info_cache_path = nested_table_info if os.path.exists(nested_table_info) else os.path.join(data_dir, 'bird_db_id2db_info.json')
    else:
        table_value_cache_path = os.path.join(data_dir, 'bird_db_id2sampled_db_values.json')
        table_info_cache_path = os.path.join(data_dir, 'bird_db_id2db_info.json')

    # Ensure cache exists (generate only if missing)
    ensure_cache(database_path, table_value_cache_path)

    print(f"Loading BIRD {split} dataset from: {data_file}")

    with open(data_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    if limit:
        raw_data = raw_data[:limit]

    data = []
    for example in tqdm(raw_data, desc=f"Processing BIRD {split}"):
        input_seq_dict = get_input_seq(
            data=example,
            database_path=database_path,
            dataset_name='bird',
            table_value_cache_path=table_value_cache_path,
            table_info_cache_path=table_info_cache_path
        )

        db_id = example['db_id']
        db_path = os.path.join(database_path, db_id, f'{db_id}.sqlite')

        data.append({
            'prompt': input_seq_dict['input_seq'],
            'schema': input_seq_dict['schema'],
            'ground_truth': {
                'db_id': example['db_id'],
                'sql': example['SQL'],
                'question': input_seq_dict['question'],
                'hint': input_seq_dict['hint'],
                'evidence': input_seq_dict['hint'],
            },
            'instruction': '',
            'db_id': example['db_id'],
            'question': input_seq_dict['question'],
            'hint': input_seq_dict['hint'],
            'gold_sql': example['SQL'],
            'db_path': db_path,
        })

    print(f"Loaded {len(data)} problems from BIRD {split}")
    return data


def load_synsql(
    split: str = 'full',
    data_dir: str = 'data',
    database_path: str = None,
    limit: Optional[int] = None
):
    """Load SynSQL-2.5M dataset from parquet files.

    Args:
        split: Dataset split ('train', 'test', or 'full')
        data_dir: Directory containing SynSQL dataset
        database_path: Path to database files (default: data_dir/databases)
        limit: Limit number of samples (for testing)

    Returns:
        List of problem dictionaries (same format as load_spider)
    """
    import pandas as pd

    if split == 'train':
        data_file = os.path.join(data_dir, 'train.parquet')
    elif split == 'test':
        data_file = os.path.join(data_dir, 'test.parquet')
    elif split == 'full':
        data_file = os.path.join(data_dir, 'full.parquet')
    else:
        raise ValueError(f"Unknown split: {split}")

    if database_path is None:
        database_path = os.path.join(data_dir, 'databases')

    print(f"Loading SynSQL {split} dataset from: {data_file}")

    df = pd.read_parquet(data_file)

    if limit:
        df = df.head(limit)

    data = []
    for idx, row in tqdm(df.iterrows(), desc=f"Processing SynSQL {split}", total=len(df)):
        db_id = row['db_id']
        db_path = os.path.join(database_path, db_id, f'{db_id}.sqlite')

        prompt_data = row['prompt']
        if isinstance(prompt_data, list) and len(prompt_data) > 0:
            prompt_text = prompt_data[0].get('content', '') if isinstance(prompt_data[0], dict) else str(prompt_data[0])
        else:
            prompt_text = str(prompt_data)

        reward_model = row.get('reward_model', {})
        if isinstance(reward_model, dict):
            ground_truth = reward_model.get('ground_truth', {})
            gold_sql = ground_truth.get('sql', row.get('sql', ''))
        else:
            gold_sql = row.get('sql', '')

        data.append({
            'prompt': prompt_text,
            'ground_truth': {
                'db_id': db_id,
                'sql': gold_sql,
                'question': row['question'],
            },
            'instruction': '',
            'db_id': db_id,
            'question': row['question'],
            'hint': '',
            'gold_sql': gold_sql,
            'db_path': db_path,
        })

    print(f"Loaded {len(data)} problems from SynSQL {split}")
    return data


def get_dataset_loader(dataset: str):
    """
    Get dataset loader function based on dataset name.

    Args:
        dataset: Dataset name ('spider-dev', 'spider-test', 'bird', 'synsql')

    Returns:
        loader_function: The appropriate loader function
    """
    if dataset in ['spider-dev', 'spider-test']:
        return load_spider
    elif dataset == 'bird':
        return load_bird
    elif dataset == 'synsql':
        return load_synsql
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
