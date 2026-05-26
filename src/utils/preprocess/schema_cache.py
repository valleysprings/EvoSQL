"""
Offline schema cache generation for Text-to-SQL.

Samples database values with enum detection strategy:
- Enum-like columns (low cardinality): capture ALL values
- High-cardinality columns: sample limited examples
"""
import os
import json
import sqlite3
from tqdm import tqdm
from utils.parser.args import load_yaml_config

# Load config
_CONFIG = load_yaml_config()
_SCHEMA_CONFIG = _CONFIG.get('schema_linking', {})


def _sample_table_values(db_file: str, table_names: list,
                         enum_threshold: int = None, max_sample: int = None,
                         max_columns_per_table: int = None) -> dict:
    """
    Sample distinct values from each column in a database.

    Strategy:
    - For enum-like columns (<=enum_threshold distinct): get ALL values
    - For high-cardinality columns: get only max_sample values
    - Limit columns per table to max_columns_per_table (for tables with 1000s of columns)
    """
    if enum_threshold is None:
        enum_threshold = _SCHEMA_CONFIG.get('enum_threshold', 100)
    if max_sample is None:
        max_sample = _SCHEMA_CONFIG.get('max_sample', 20)
    if max_columns_per_table is None:
        max_columns_per_table = _SCHEMA_CONFIG.get('max_columns_per_table', 0)

    db_values_dict = {}
    try:
        conn = sqlite3.connect(db_file, timeout=10)
        cursor = conn.cursor()

        for table_name in table_names:
            try:
                cursor.execute(f"PRAGMA table_info(`{table_name}`);")
                columns = cursor.fetchall()
                all_column_names = [col[1] for col in columns]

                # Get PK columns
                pk_columns = {col[1] for col in columns if col[5] > 0}  # col[5] is pk flag

                # Get FK columns
                fk_columns = set()
                try:
                    cursor.execute(f"PRAGMA foreign_key_list(`{table_name}`);")
                    fk_columns = {row[3] for row in cursor.fetchall()}  # row[3] is 'from' column
                except:
                    pass

                # Prioritize: PK/FK first, then others
                key_columns = [c for c in all_column_names if c in pk_columns or c in fk_columns]
                other_columns = [c for c in all_column_names if c not in pk_columns and c not in fk_columns]
                column_names = key_columns + other_columns

                # Limit columns if specified (but always keep all PK/FK)
                if max_columns_per_table > 0 and len(column_names) > max_columns_per_table:
                    column_names = column_names[:max_columns_per_table]

                for column_name in column_names:
                    try:
                        cursor.execute(f"""
                            SELECT COUNT(DISTINCT `{column_name}`)
                            FROM `{table_name}`
                            WHERE `{column_name}` IS NOT NULL AND `{column_name}` != ''
                        """)
                        distinct_count = cursor.fetchone()[0]
                    except:
                        distinct_count = 999999

                    if distinct_count <= enum_threshold:
                        query = f"""
                            SELECT DISTINCT `{column_name}`
                            FROM `{table_name}`
                            WHERE `{column_name}` IS NOT NULL AND `{column_name}` != ''
                        """
                    else:
                        query = f"""
                            SELECT DISTINCT `{column_name}`
                            FROM `{table_name}`
                            WHERE `{column_name}` IS NOT NULL AND `{column_name}` != ''
                            LIMIT {max_sample}
                        """
                    try:
                        cursor.execute(query)
                        values = [v[0] for v in cursor.fetchall()]
                        clean_values = []
                        for v in values:
                            if isinstance(v, bytes):
                                continue
                            if isinstance(v, str):
                                v = v[:200]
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


CACHE_PARAMS = {"enum_threshold": 30, "max_sample": 5, "version": 2}


def ensure_cache(database_path: str, output_path: str, force_refresh: bool = False):
    """Ensure sampled_db_values cache exists. Regenerate if params changed or missing."""
    if os.path.exists(output_path) and not force_refresh:
        try:
            with open(output_path, 'r') as f:
                cache = json.load(f)
            if cache.get("__meta__") == CACHE_PARAMS:
                return
            print(f"  [Cache] Parameters changed, rebuilding...")
        except:
            pass

    if not os.path.exists(database_path):
        return

    print(f"  [Cache] Generating cache for {database_path}...")
    db_dirs = [d for d in os.listdir(database_path)
               if os.path.isdir(os.path.join(database_path, d))]

    db_id2sampled_values = {"__meta__": CACHE_PARAMS}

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
