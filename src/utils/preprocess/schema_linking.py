"""
Schema processing for Text-to-SQL.

Simplified: generates complete DDL with example values from cache.
"""
import json
import re
from collections import OrderedDict

_JSON_FILE_CACHE = {}
_APPROX_PROMPT_TOKEN_BUDGET = 24000
_COMMON_QUESTION_TERMS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "list",
    "of",
    "on",
    "or",
    "show",
    "the",
    "to",
    "what",
    "which",
    "who",
}


# SQL identifier formatting
SQL_RESERVED_WORDS = {'IDENTIFIED', 'FOREIGN', 'CONSTRAINT', 'USER', 'POSITION', 'DESCRIBE', 'CHECK', 'RECURSIVE', 'REAL', 'CONTINUE', 'GLOBAL', 'RLIKE', 'INSENSITIVE', 'BOOLEAN', 'CHAR', 'ROLE', 'CASE', 'SCHEMA', 'CLOB', 'RESIGNAL', 'ROW', 'DEC', 'TOP', 'EXCEPT', 'SENSITIVE', 'OUT', 'RENAME', 'READS', 'BLOB', 'INT', 'EXTERNAL', 'LOCALTIMESTAMP', 'DECLARE', 'DO', 'AS', 'OVER', 'CONDITION', 'SELECT', 'SAVEPOINT', 'WITHIN', 'ELSEIF', 'UNLOCK', 'DATABASE', 'TRIGGER', 'ACCESS', 'FALSE', 'BREAK', 'ITERATE', 'SMALLINT', 'ASC', 'YEAR', 'DELETE', 'ROLLBACK', 'ON', 'ESCAPE', 'CREATE', 'MONTH', 'SPECIFIC', 'SESSION', 'SQLSTATE', 'HOLD', 'SET', 'EXPLAIN', 'RETURN', 'ROWNUM', 'BINARY', 'SYSDATE', 'SQLWARNING', 'EXTEND', 'CAST', 'FOR', 'TERMINATED', 'VIEW', 'TRAILING', 'HOUR', 'VARYING', 'RESTRICT', 'RIGHT', 'DISTINCT', 'JOIN', 'UNKNOWN', 'VALUES', 'TABLE', 'OR', 'DOUBLE', 'DROP', 'COMMIT', 'PRECISION', 'LANGUAGE', 'START', 'INTERSECT', 'IGNORE', 'NULL', 'CURRENT_DATE', 'LOCK', 'INTO', 'NEW', 'DESC', 'STATIC', 'MODIFIES', 'GRANT', 'VALUE', 'LIMIT', 'MODULE', 'DATE', 'LOCALTIME', 'PERCENT', 'REPEAT', 'FULL', 'USAGE', 'ORDER', 'WHEN', 'PRIMARY', 'BETWEEN', 'CURSOR', 'DECIMAL', 'HAVING', 'IF', 'FILTER', 'INDEX', 'ILIKE', 'VARCHAR', 'EXEC', 'USING', 'ROWS', 'PLACING', 'WHILE', 'EXECUTE', 'EACH', 'LEFT', 'FLOAT', 'COLLATE', 'CURRENT_TIME', 'OPEN', 'RANGE', 'CROSS', 'FUNCTION', 'TIME', 'BOTH', 'NOT', 'CONVERT', 'NCHAR', 'KEY', 'DEFAULT', 'LIKE', 'ANALYZE', 'EXISTS', 'IN', 'BIT', 'INOUT', 'SUM', 'NUMERIC', 'AFTER', 'LEAVE', 'INSERT', 'TO', 'COUNT', 'THEN', 'BEFORE', 'OUTER', 'COLUMN', 'ONLY', 'END', 'PROCEDURE', 'OFFSET', 'ADD', 'INNER', 'RELEASE', 'FROM', 'DAY', 'NO', 'CALL', 'BY', 'LOCAL', 'ZONE', 'TRUE', 'EXIT', 'LEADING', 'INTEGER', 'MERGE', 'OLD', 'AVG', 'MIN', 'SQL', 'LOOP', 'SIGNAL', 'REFERENCES', 'MINUTE', 'UNIQUE', 'GENERATED', 'ALL', 'MATCH', 'CASCADE', 'UNION', 'COMMENT', 'FETCH', 'UNDO', 'UPDATE', 'WHERE', 'ELSE', 'PARTITION', 'BIGINT', 'CHARACTER', 'CURRENT_TIMESTAMP', 'ALTER', 'INTERVAL', 'REVOKE', 'CONNECT', 'WITH', 'TIMESTAMP', 'GROUP', 'BEGIN', 'CURRENT', 'REGEXP', 'NATURAL', 'SOME', 'SQLEXCEPTION', 'MAX', 'SUBSTRING', 'OF', 'AND', 'REPLACE', 'IS'}
SPECIAL_CHARS_PATTERN = re.compile(r'[^a-zA-Z0-9_]')

INPUT_PROMPT_TEMPLATE = '''Database: {db_engine}

Schema:
{db_details}

Question: {question}
Hint: {hint}'''


def _load_json_cached(path):
    cached = _JSON_FILE_CACHE.get(path)
    if cached is not None:
        return cached

    with open(path, 'r') as f:
        data = json.load(f)

    _JSON_FILE_CACHE[path] = data
    return data


def needs_backticks(identifier):
    return identifier.upper() in SQL_RESERVED_WORDS or SPECIAL_CHARS_PATTERN.search(identifier)


def format_identifier(identifier):
    return f'`{identifier}`' if needs_backticks(identifier) else identifier


def _approx_token_count(text):
    return len(re.findall(r"\w+|[^\w\s]", text))


def _normalized_terms(text):
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text).lower())
        if len(token) > 1 and token not in _COMMON_QUESTION_TERMS
    }


def _truncate_example_value(value, value_char_limit):
    if isinstance(value, str) and value_char_limit > 0 and len(value) > value_char_limit:
        return value[: value_char_limit - 3] + "..."
    return value


def _format_example_values(column_values, value_char_limit):
    cleaned_values = [_truncate_example_value(value, value_char_limit) for value in column_values]
    return json.dumps(cleaned_values, ensure_ascii=False)


def _select_relevant_tables(db_info, question, max_tables):
    question_terms = _normalized_terms(question)
    table_names = db_info["table_names_original"]
    if not question_terms:
        return list(range(min(max_tables, len(table_names))))

    scored_tables = []
    for table_idx, table_name in enumerate(table_names):
        score = len(question_terms & _normalized_terms(table_name)) * 4
        for inner_idx, column_name in db_info["column_names_original"]:
            if inner_idx != table_idx:
                continue
            score += len(question_terms & _normalized_terms(column_name))
        for inner_idx, column_comment in db_info["column_names"]:
            if inner_idx != table_idx:
                continue
            score += len(question_terms & _normalized_terms(column_comment))
        scored_tables.append((score, table_idx))

    scored_tables.sort(key=lambda item: (-item[0], item[1]))
    selected = [table_idx for score, table_idx in scored_tables if score > 0][:max_tables]
    if not selected:
        return list(range(min(max_tables, len(table_names))))

    selected_set = set(selected)
    for src_idx, tgt_idx in db_info.get("foreign_keys", []):
        src_table = db_info["column_names_original"][src_idx][0]
        tgt_table = db_info["column_names_original"][tgt_idx][0]
        if src_table in selected_set or tgt_table in selected_set:
            selected_set.add(src_table)
            if len(selected_set) < max_tables:
                selected_set.add(tgt_table)
        if len(selected_set) >= max_tables:
            break

    ordered_selected = [table_idx for _, table_idx in scored_tables if table_idx in selected_set]
    return ordered_selected[:max_tables]


def _build_schema_summary(db_info, table_indices):
    lines = []
    selected = set(table_indices)
    for table_idx, table_name in enumerate(db_info["table_names_original"]):
        if table_idx not in selected:
            continue
        column_names = [
            column_name
            for inner_idx, column_name in db_info["column_names_original"]
            if inner_idx == table_idx
        ]
        preview_columns = ", ".join(column_names[:12])
        if len(column_names) > 12:
            preview_columns += ", ..."
        lines.append(f"{format_identifier(table_name)}({preview_columns})")
    return "\n".join(lines)


def obtain_db_details(
    db_info,
    sampled_db_values_dict,
    table_indices=None,
    max_examples=3,
    value_char_limit=48,
    include_comments=True,
):
    """Generate DDL with optional compression for example values and comments."""
    db_details = []
    selected_table_indices = (
        set(range(len(db_info["table_names_original"]))) if table_indices is None else set(table_indices)
    )

    for outer_table_idx, table_name in enumerate(db_info["table_names_original"]):
        if outer_table_idx not in selected_table_indices:
            continue
        column_info_list = []
        pk_columns = []
        fk_info = []

        for column_idx, ((inner_table_idx, column_name), (_, column_comment), column_type) in enumerate(zip(
            db_info["column_names_original"], db_info["column_names"], db_info["column_types"]
            )):
            if inner_table_idx != outer_table_idx:
                continue

            # Get example values with optional compression.
            key = f"{table_name}.{column_name}".lower()
            if max_examples > 0:
                column_values = sampled_db_values_dict.get(key, [])[:max_examples]
            else:
                column_values = []

            # Format column info
            same_as_comment = column_name.lower() == column_comment.lower().replace(" ", "_")
            if not include_comments or same_as_comment or not column_comment.strip():
                column_info = f"    {format_identifier(column_name)} {column_type},"
            else:
                column_info = f"    {format_identifier(column_name)} {column_type}, -- {column_comment}"

            if column_values:
                column_info += f" -- example: {_format_example_values(column_values, value_char_limit)}"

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
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    question = str(data["question"]).strip()
    hint = str(data.get(ek_key, "") or "").strip()
    relevance_text = f"{question}\n{hint}".strip()

    db_info_data = _load_json_cached(table_info_cache_path)
    if isinstance(db_info_data, list):
        db_id2db_info = {item["db_id"]: item for item in db_info_data}
    else:
        db_id2db_info = db_info_data
    db_id2sampled_db_values = _load_json_cached(table_value_cache_path)

    db_id = data["db_id"].replace('\n', '')
    db_info = db_id2db_info[db_id]
    sampled_db_values = db_id2sampled_db_values[db_id]
    db_details = obtain_db_details(db_info, sampled_db_values)

    input_seq = INPUT_PROMPT_TEMPLATE.format(
        db_engine="SQLite",
        db_details=db_details,
        question=question,
        hint=hint,
    )
    if _approx_token_count(input_seq) > _APPROX_PROMPT_TOKEN_BUDGET:
        compression_variants = [
            {
                "db_details": obtain_db_details(
                    db_info,
                    sampled_db_values,
                    max_examples=1,
                    value_char_limit=24,
                )
            },
            {
                "db_details": obtain_db_details(
                    db_info,
                    sampled_db_values,
                    max_examples=0,
                    include_comments=False,
                )
            },
            {
                "db_details": obtain_db_details(
                    db_info,
                    sampled_db_values,
                    table_indices=_select_relevant_tables(db_info, relevance_text, max_tables=8),
                    max_examples=0,
                    include_comments=False,
                )
            },
            {
                "db_details": _build_schema_summary(
                    db_info,
                    _select_relevant_tables(db_info, relevance_text, max_tables=6),
                )
            },
        ]

        for variant in compression_variants:
            candidate_db_details = variant["db_details"]
            candidate_input_seq = INPUT_PROMPT_TEMPLATE.format(
                db_engine="SQLite",
                db_details=candidate_db_details,
                question=question,
                hint=hint,
            )
            if _approx_token_count(candidate_input_seq) <= _APPROX_PROMPT_TOKEN_BUDGET:
                db_details = candidate_db_details
                input_seq = candidate_input_seq
                break
        else:
            db_details = compression_variants[-1]["db_details"]
            input_seq = INPUT_PROMPT_TEMPLATE.format(
                db_engine="SQLite",
                db_details=db_details,
                question=question,
                hint=hint,
            )

    return {
        "input_seq": input_seq,
        "output_seq": data[output_key],
        "schema": db_details,
        "question": question,
        "hint": hint,
    }
