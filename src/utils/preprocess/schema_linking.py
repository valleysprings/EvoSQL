"""
Schema processing for Text-to-SQL.

Simplified: generates complete DDL with example values from cache.
"""
import json
import re
from collections import OrderedDict


# SQL identifier formatting
SQL_RESERVED_WORDS = {'IDENTIFIED', 'FOREIGN', 'CONSTRAINT', 'USER', 'POSITION', 'DESCRIBE', 'CHECK', 'RECURSIVE', 'REAL', 'CONTINUE', 'GLOBAL', 'RLIKE', 'INSENSITIVE', 'BOOLEAN', 'CHAR', 'ROLE', 'CASE', 'SCHEMA', 'CLOB', 'RESIGNAL', 'ROW', 'DEC', 'TOP', 'EXCEPT', 'SENSITIVE', 'OUT', 'RENAME', 'READS', 'BLOB', 'INT', 'EXTERNAL', 'LOCALTIMESTAMP', 'DECLARE', 'DO', 'AS', 'OVER', 'CONDITION', 'SELECT', 'SAVEPOINT', 'WITHIN', 'ELSEIF', 'UNLOCK', 'DATABASE', 'TRIGGER', 'ACCESS', 'FALSE', 'BREAK', 'ITERATE', 'SMALLINT', 'ASC', 'YEAR', 'DELETE', 'ROLLBACK', 'ON', 'ESCAPE', 'CREATE', 'MONTH', 'SPECIFIC', 'SESSION', 'SQLSTATE', 'HOLD', 'SET', 'EXPLAIN', 'RETURN', 'ROWNUM', 'BINARY', 'SYSDATE', 'SQLWARNING', 'EXTEND', 'CAST', 'FOR', 'TERMINATED', 'VIEW', 'TRAILING', 'HOUR', 'VARYING', 'RESTRICT', 'RIGHT', 'DISTINCT', 'JOIN', 'UNKNOWN', 'VALUES', 'TABLE', 'OR', 'DOUBLE', 'DROP', 'COMMIT', 'PRECISION', 'LANGUAGE', 'START', 'INTERSECT', 'IGNORE', 'NULL', 'CURRENT_DATE', 'LOCK', 'INTO', 'NEW', 'DESC', 'STATIC', 'MODIFIES', 'GRANT', 'VALUE', 'LIMIT', 'MODULE', 'DATE', 'LOCALTIME', 'PERCENT', 'REPEAT', 'FULL', 'USAGE', 'ORDER', 'WHEN', 'PRIMARY', 'BETWEEN', 'CURSOR', 'DECIMAL', 'HAVING', 'IF', 'FILTER', 'INDEX', 'ILIKE', 'VARCHAR', 'EXEC', 'USING', 'ROWS', 'PLACING', 'WHILE', 'EXECUTE', 'EACH', 'LEFT', 'FLOAT', 'COLLATE', 'CURRENT_TIME', 'OPEN', 'RANGE', 'CROSS', 'FUNCTION', 'TIME', 'BOTH', 'NOT', 'CONVERT', 'NCHAR', 'KEY', 'DEFAULT', 'LIKE', 'ANALYZE', 'EXISTS', 'IN', 'BIT', 'INOUT', 'SUM', 'NUMERIC', 'AFTER', 'LEAVE', 'INSERT', 'TO', 'COUNT', 'THEN', 'BEFORE', 'OUTER', 'COLUMN', 'ONLY', 'END', 'PROCEDURE', 'OFFSET', 'ADD', 'INNER', 'RELEASE', 'FROM', 'DAY', 'NO', 'CALL', 'BY', 'LOCAL', 'ZONE', 'TRUE', 'EXIT', 'LEADING', 'INTEGER', 'MERGE', 'OLD', 'AVG', 'MIN', 'SQL', 'LOOP', 'SIGNAL', 'REFERENCES', 'MINUTE', 'UNIQUE', 'GENERATED', 'ALL', 'MATCH', 'CASCADE', 'UNION', 'COMMENT', 'FETCH', 'UNDO', 'UPDATE', 'WHERE', 'ELSE', 'PARTITION', 'BIGINT', 'CHARACTER', 'CURRENT_TIMESTAMP', 'ALTER', 'INTERVAL', 'REVOKE', 'CONNECT', 'WITH', 'TIMESTAMP', 'GROUP', 'BEGIN', 'CURRENT', 'REGEXP', 'NATURAL', 'SOME', 'SQLEXCEPTION', 'MAX', 'SUBSTRING', 'OF', 'AND', 'REPLACE', 'IS'}
SPECIAL_CHARS_PATTERN = re.compile(r'[^a-zA-Z0-9_]')

INPUT_PROMPT_TEMPLATE = '''Database: {db_engine}

Schema:
{db_details}

Question: {question}'''


def needs_backticks(identifier):
    return identifier.upper() in SQL_RESERVED_WORDS or SPECIAL_CHARS_PATTERN.search(identifier)


def format_identifier(identifier):
    return f'`{identifier}`' if needs_backticks(identifier) else identifier


def obtain_db_details(db_info, sampled_db_values_dict):
    """Generate complete DDL (all tables/columns) with top 3 example values."""
    db_details = []

    for outer_table_idx, table_name in enumerate(db_info["table_names_original"]):
        column_info_list = []
        pk_columns = []
        fk_info = []

        for column_idx, ((inner_table_idx, column_name), (_, column_comment), column_type) in enumerate(zip(
            db_info["column_names_original"], db_info["column_names"], db_info["column_types"]
        )):
            if inner_table_idx != outer_table_idx:
                continue

            # Get example values (top 3)
            key = f"{table_name}.{column_name}".lower()
            column_values = sampled_db_values_dict.get(key, [])[:3]

            # Format column info
            if column_name.lower() == column_comment.lower().replace(" ", "_") or not column_comment.strip():
                column_info = f'    {format_identifier(column_name)} {column_type},'
                if column_values:
                    column_info += f" -- example: {column_values}"
            else:
                column_info = f'    {format_identifier(column_name)} {column_type}, -- {column_comment}'
                if column_values:
                    column_info += f", example: {column_values}"

            column_info_list.append(column_info)

            # Collect PK info
            for pk_idx in db_info["primary_keys"]:
                if (isinstance(pk_idx, int) and column_idx == pk_idx) or (isinstance(pk_idx, list) and column_idx in pk_idx):
                    pk_columns.append(column_name)

            # Collect FK info
            for (src_idx, tgt_idx) in db_info["foreign_keys"]:
                if column_idx == src_idx:
                    src_table = db_info["table_names_original"][db_info["column_names_original"][src_idx][0]]
                    src_col = db_info["column_names_original"][src_idx][1]
                    tgt_table = db_info["table_names_original"][db_info["column_names_original"][tgt_idx][0]]
                    tgt_col = db_info["column_names_original"][tgt_idx][1]
                    fk_info.append(f'    CONSTRAINT fk_{src_table.lower().replace(" ", "_")}_{src_col.lower().replace(" ", "_")} FOREIGN KEY ({format_identifier(src_col)}) REFERENCES {format_identifier(tgt_table)} ({format_identifier(tgt_col)}),')

        if column_info_list:
            pk_columns = list(OrderedDict.fromkeys(pk_columns))
            pk_info = [f'    PRIMARY KEY ({", ".join(format_identifier(c) for c in pk_columns)}),'] if pk_columns else []
            fk_info = list(OrderedDict.fromkeys(fk_info))

            table_ddl = f'CREATE TABLE {format_identifier(table_name)} (\n'
            table_ddl += "\n".join(column_info_list + pk_info + fk_info)
            if table_ddl.endswith(","):
                table_ddl = table_ddl[:-1]
            table_ddl += "\n);"
            db_details.append(table_ddl)

    return "\n\n".join(db_details)


def get_input_seq(data, database_path, dataset_name, table_value_cache_path, table_info_cache_path, input_prompt=None):
    """Generate input sequence with complete DDL."""
    if dataset_name == 'bird':
        output_key, ek_key = "SQL", "evidence"
    elif dataset_name in ['spider-dev', 'spider-test']:
        output_key, ek_key = "query", "external_knowledge"
        data[ek_key] = ""
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    question = data[ek_key] + "\n" + data["question"] if data.get(ek_key, "").strip() else data["question"]

    with open(table_info_cache_path, 'r') as f:
        db_id2db_info = json.load(f)
    with open(table_value_cache_path, 'r') as f:
        db_id2sampled_db_values = json.load(f)

    db_id = data["db_id"].replace('\n', '')
    db_details = obtain_db_details(db_id2db_info[db_id], db_id2sampled_db_values[db_id])

    input_seq = INPUT_PROMPT_TEMPLATE.format(db_engine="SQLite", db_details=db_details, question=question)
    return {"input_seq": input_seq, "output_seq": data[output_key], "schema": db_details}
