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

from utils.preprocess.input_seq import get_input_seq


# =============================================================================
# Cache Generation (auto-regenerate on each run)
# =============================================================================

def _sample_table_values(db_file: str, table_names: list,
                         enum_threshold: int = 100, max_sample: int = 20) -> dict:
    """
    Sample distinct values from each column in a database.

    Strategy:
    - For enum-like columns (<=enum_threshold distinct): get ALL values
    - For high-cardinality columns: get only max_sample values

    This ensures we capture all enum values (like 'Continuation School')
    while limiting high-cardinality columns (IDs, names).
    """
    db_values_dict = {}
    try:
        conn = sqlite3.connect(db_file, timeout=10)
        cursor = conn.cursor()

        for table_name in table_names:
            try:
                cursor.execute(f"PRAGMA table_info(`{table_name}`);")
                columns = cursor.fetchall()
                column_names = [col[1] for col in columns]

                for column_name in column_names:
                    # First, count distinct values to detect enum-like columns
                    try:
                        cursor.execute(f"""
                            SELECT COUNT(DISTINCT `{column_name}`)
                            FROM `{table_name}`
                            WHERE `{column_name}` IS NOT NULL AND `{column_name}` != ''
                        """)
                        distinct_count = cursor.fetchone()[0]
                    except:
                        distinct_count = 999999  # Assume high cardinality on error

                    # If enum-like (low cardinality), get all; otherwise limit to max_sample
                    if distinct_count <= enum_threshold:
                        # Enum-like column: get ALL values
                        query = f"""
                            SELECT DISTINCT `{column_name}`
                            FROM `{table_name}`
                            WHERE `{column_name}` IS NOT NULL AND `{column_name}` != ''
                        """
                    else:
                        # High-cardinality column: sample only max_sample
                        query = f"""
                            SELECT DISTINCT `{column_name}`
                            FROM `{table_name}`
                            WHERE `{column_name}` IS NOT NULL AND `{column_name}` != ''
                            LIMIT {max_sample}
                        """
                    try:
                        cursor.execute(query)
                        values = [v[0] for v in cursor.fetchall()]
                        # Skip bytes (BLOB), truncate long strings
                        clean_values = []
                        for v in values:
                            if isinstance(v, bytes):
                                continue  # Skip binary data
                            if isinstance(v, str):
                                v = v[:200]  # Truncate long strings
                            clean_values.append(v)
                        if clean_values:
                            db_values_dict[f"{table_name}.{column_name}".lower()] = clean_values
                    except:
                        pass
            except:
                pass

        cursor.close()
        conn.close()
    except:
        pass

    return db_values_dict


# Cache parameters - change these to trigger rebuild
# enum_threshold: columns with <=N distinct values get ALL values (true enums like status, type)
# max_sample: high-cardinality columns get only N examples (IDs, names, etc.)
# CACHE_PARAMS = {"enum_threshold": 100, "max_sample": 20, "version": 1}  
CACHE_PARAMS = {"enum_threshold": 30, "max_sample": 5, "version": 2}


def _ensure_cache(database_path: str, output_path: str, force_refresh: bool = False):
    """Ensure sampled_db_values cache exists. Regenerate if params changed or missing."""
    # Check if cache exists and params match
    if os.path.exists(output_path) and not force_refresh:
        try:
            with open(output_path, 'r') as f:
                cache = json.load(f)
            # Check if params match (stored in __meta__)
            if cache.get("__meta__") == CACHE_PARAMS:
                return  # Cache is valid
            print(f"  [Cache] Parameters changed, rebuilding...")
        except:
            pass

    if not os.path.exists(database_path):
        return

    print(f"  [Cache] Generating cache for {database_path}...")
    db_dirs = [d for d in os.listdir(database_path)
               if os.path.isdir(os.path.join(database_path, d))]

    db_id2sampled_values = {"__meta__": CACHE_PARAMS}  # Store params for validation

    for db_id in tqdm(db_dirs, desc="Scanning databases"):
        db_file = os.path.join(database_path, db_id, f"{db_id}.sqlite")
        if not os.path.exists(db_file):
            continue

        try:
            conn = sqlite3.connect(db_file, timeout=10)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [t[0] for t in cursor.fetchall()]
            cursor.close()
            conn.close()

            db_id2sampled_values[db_id] = _sample_table_values(
                db_file, tables,
                enum_threshold=CACHE_PARAMS["enum_threshold"],
                max_sample=CACHE_PARAMS["max_sample"]
            )
        except:
            pass

    with open(output_path, 'w') as f:
        json.dump(db_id2sampled_values, f, indent=2)

    n_dbs = len([k for k in db_id2sampled_values if k != "__meta__"])
    print(f"  [Cache] Generated {n_dbs} dbs (enum<={CACHE_PARAMS['enum_threshold']}: all, high-card: {CACHE_PARAMS['max_sample']})")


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
    _ensure_cache(database_path, table_value_cache_path)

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
                'question': example['question']
            },
            'instruction': '',
            'db_id': example['db_id'],
            'question': example['question'],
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
        data_file = os.path.join(data_dir, 'train.json')
    else:
        raise ValueError(f"Unknown split: {split}")

    if database_path is None:
        database_path = os.path.join(data_dir, 'database')

    table_value_cache_path = os.path.join(data_dir, 'bird_db_id2sampled_db_values.json')
    table_info_cache_path = os.path.join(data_dir, 'bird_db_id2db_info.json')

    # Ensure cache exists (generate only if missing)
    _ensure_cache(database_path, table_value_cache_path)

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
                'question': example['question'],
                'evidence': example.get('evidence', '')
            },
            'instruction': '',
            'db_id': example['db_id'],
            'question': example['question'],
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
            'gold_sql': gold_sql,
            'db_path': db_path,
        })

    print(f"Loaded {len(data)} problems from SynSQL {split}")
    return data
