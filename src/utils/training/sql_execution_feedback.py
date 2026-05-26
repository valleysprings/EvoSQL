"""Shared SQL execution feedback formatting for SDPO teachers."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from concurrent.futures import TimeoutError as FuturesTimeoutError
from functools import lru_cache
from typing import Any, Dict, List, Sequence

from utils.training.sdpo_semantic_config import get_execution_feedback_config


def normalize_sql(sql: str) -> str:
    return " ".join((sql or "").strip().split())


def _strip_sql_terminator(sql: str) -> str:
    stripped = (sql or "").strip()
    while stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()
    return stripped


def _is_sqlite_timeout(exc: Exception) -> bool:
    return isinstance(exc, sqlite3.OperationalError) and "interrupted" in str(exc).lower()


def get_execution_timeout_seconds() -> int:
    return get_execution_feedback_config()["timeout_seconds"]


def _cfg_int(name: str, override: int | None = None) -> int:
    if override is not None and override > 0:
        return int(override)
    return get_execution_feedback_config()[name]


@lru_cache(maxsize=2)
def _feedback_tokenizer(tokenizer_path: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _json_dumps(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _token_len(text: str) -> int:
    cfg = get_execution_feedback_config()
    tokenizer_path = str(cfg.get("tokenizer") or "models/qwen2.5-coder-3b")
    try:
        tokenizer = _feedback_tokenizer(tokenizer_path)
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return max(1, len(text) // 4)


def _truncate_text_to_token_budget(text: Any, max_tokens: int) -> str:
    raw = str(text)
    if _token_len(raw) <= max_tokens:
        return raw
    tokenizer_path = str(get_execution_feedback_config().get("tokenizer") or "models/qwen2.5-coder-3b")
    try:
        tokenizer = _feedback_tokenizer(tokenizer_path)
        ids = tokenizer.encode(raw, add_special_tokens=False)
        kept = ids[: max(1, max_tokens - 1)]
        return tokenizer.decode(kept) + "..."
    except Exception:
        return raw[: max(1, max_tokens * 4 - 3)] + "..."


def _summarize_rows_for_token_budget(rows: Sequence[Sequence[Any]], cell_tokens: int) -> List[List[Any]]:
    summarized: List[List[Any]] = []
    for row in rows:
        summarized.append(
            [
                value
                if value is None or isinstance(value, (int, float, bool))
                else _truncate_text_to_token_budget(value, cell_tokens)
                for value in row
            ]
        )
    return summarized


def _cap_exec_payload(payload: Dict[str, Any]) -> str:
    max_tokens = int(get_execution_feedback_config().get("max_tokens", 250))
    if max_tokens <= 0:
        return _json_dumps(payload)

    text = _json_dumps(payload)
    status = payload.get("status", "UNKNOWN")
    # Avoid tokenizing multi-million-row execution payloads just to discover
    # they exceed a tiny feedback budget. Large successful results are capped
    # below using row and cell previews.
    if not (status == "EXEC_OK" and len(text) > max_tokens * 32) and _token_len(text) <= max_tokens:
        return text

    capped = dict(payload)
    capped["result_truncated"] = True

    if status == "EXEC_OK":
        rows = payload.get("rows", [])
        if not isinstance(rows, list):
            rows = []
        for keep_rows in [10, 5, 3, 2, 1]:
            if not rows:
                break
            for cell_tokens in [64, 32, 16, 8]:
                capped["rows"] = _summarize_rows_for_token_budget(rows[:keep_rows], cell_tokens)
                text = _json_dumps(capped)
                if _token_len(text) <= max_tokens:
                    return text
        capped["rows"] = []
        text = _json_dumps(capped)
        if _token_len(text) <= max_tokens:
            return text

    if "error" in capped:
        capped["error"] = _truncate_text_to_token_budget(capped.get("error", ""), max(16, max_tokens - 32))
    if "db_path" in capped:
        capped["db_path"] = _truncate_text_to_token_budget(capped.get("db_path", ""), max(16, max_tokens - 32))
    text = _json_dumps(capped)
    if _token_len(text) <= max_tokens:
        return text

    return _json_dumps({"status": status, "result_truncated": True})


def summarize_sql_value(value: Any, limit: int | None = None) -> Any:
    if value is None or isinstance(value, (int, float, bool)):
        return value
    cell_limit = _cfg_int("preview_cell_limit", limit)
    text = str(value)
    if len(text) <= cell_limit:
        return text
    return text[: cell_limit - 3] + "..."


def summarize_sql_rows(rows: Sequence[Sequence[Any]], cell_limit: int | None = None) -> List[List[Any]]:
    return [[summarize_sql_value(value, cell_limit) for value in row] for row in rows]


def materialize_sql_rows(rows: Sequence[Sequence[Any]]) -> List[List[Any]]:
    materialized: List[List[Any]] = []
    for row in rows:
        materialized_row: List[Any] = []
        for value in row:
            if value is None or isinstance(value, (int, float, bool, str)):
                materialized_row.append(value)
            else:
                materialized_row.append(str(value))
        materialized.append(materialized_row)
    return materialized


def execute_sql_for_feedback(
    db_path: str,
    sql: str,
    preview_row_limit: int | None = None,
    preview_cell_limit: int | None = None,
) -> Dict[str, Any]:
    sql = _strip_sql_terminator(normalize_sql(sql))
    if not sql:
        return {"status": "NO_SQL"}
    if not db_path or not os.path.isfile(db_path):
        return {"status": "DB_MISSING", "db_path": db_path or ""}

    deadline = time.monotonic() + get_execution_timeout_seconds()
    conn = sqlite3.connect(db_path)
    conn.text_factory = lambda b: b.decode(errors="ignore")
    try:
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        row_count = len(rows)

        return {
            "status": "EXEC_EMPTY" if row_count == 0 else "EXEC_OK",
            "row_count": row_count,
            "row_count_exact": True,
            "result_truncated": False,
            "rows": materialize_sql_rows(rows),
        }
    except Exception as exc:
        if _is_sqlite_timeout(exc):
            return {"status": "TIMEOUT"}
        return {
            "status": "EXEC_ERROR",
            "row_count": 0,
            "preview": [],
            "error": str(exc),
        }
    finally:
        conn.close()


def format_exec_result(exec_result: Dict[str, Any]) -> str:
    status = exec_result.get("status", "UNKNOWN")
    if status == "INVALID_SQL_FORMAT":
        return _cap_exec_payload(
            {"status": "INVALID_SQL_FORMAT", "error": "Unable to parse a valid SQL answer from the rollout output."},
        )
    if status == "NO_SQL":
        return _cap_exec_payload({"status": "NO_SQL", "error": "No SQL provided."})
    if status == "DB_MISSING":
        return _cap_exec_payload(
            {"status": "DB_MISSING", "db_path": exec_result.get("db_path", "")},
        )
    if status == "TIMEOUT":
        return _cap_exec_payload({"status": "TIMEOUT"})
    if status == "EXEC_ERROR":
        return _cap_exec_payload(
            {"status": "EXEC_ERROR", "error": exec_result.get("error", "Unknown execution error")},
        )
    if status == "EXEC_EMPTY":
        return _cap_exec_payload({"status": "EXEC_EMPTY", "row_count": 0, "rows": []})
    if status == "EXEC_OK":
        return _cap_exec_payload(
            {
                "status": "EXEC_OK",
                "row_count": int(exec_result.get("row_count", 0)),
                "rows": exec_result.get("rows", []),
            },
        )
    return _cap_exec_payload({"status": status})


def format_sql_execution_result(db_path: str, sql: str) -> str:
    return format_exec_result(execute_sql_for_feedback(db_path=db_path, sql=sql))


def _worker_error_result(error: Exception) -> Dict[str, Any]:
    return {
        "status": "EXEC_ERROR",
        "row_count": 0,
        "preview": [],
        "error": f"Worker error: {error}",
    }


def execute_sql_feedback_batch(
    db_paths: Sequence[str],
    sqls: Sequence[str],
    *,
    timeout: int | None = None,
    num_workers: int | None = None,
) -> List[Dict[str, Any]]:
    """Execute SQL feedback queries in parallel with per-query hard timeout."""
    if len(db_paths) != len(sqls):
        raise ValueError("db_paths and sqls must have the same length")
    if not db_paths:
        return []

    hard_timeout = int(timeout or get_execution_timeout_seconds())
    workers = int(num_workers or os.environ.get("SDPO_SEED_EXEC_WORKERS", "32"))
    workers = max(1, min(workers, len(db_paths)))

    try:
        from pebble import ProcessPool
    except ImportError as exc:
        raise RuntimeError(
            "pebble is required for SDPO seed SQL execution hard timeouts. "
            "Run inside the training conda environment instead of falling back to slow serial execution."
        ) from exc

    results: List[Dict[str, Any] | None] = [None] * len(db_paths)
    with ProcessPool(max_workers=workers) as pool:
        futures = {}
        for idx, (db_path, sql) in enumerate(zip(db_paths, sqls)):
            future = pool.schedule(
                execute_sql_for_feedback,
                kwargs={"db_path": db_path, "sql": sql},
                timeout=hard_timeout,
            )
            futures[future] = idx

        for future, idx in futures.items():
            try:
                results[idx] = future.result()
            except FuturesTimeoutError:
                results[idx] = {"status": "TIMEOUT"}
            except Exception as exc:
                results[idx] = _worker_error_result(exc)

    return [result if result is not None else {"status": "TIMEOUT"} for result in results]


def format_sql_execution_results_batch(
    db_paths: Sequence[str],
    sqls: Sequence[str],
    *,
    timeout: int | None = None,
    num_workers: int | None = None,
) -> List[str]:
    return [
        format_exec_result(result)
        for result in execute_sql_feedback_batch(
            db_paths,
            sqls,
            timeout=timeout,
            num_workers=num_workers,
        )
    ]
