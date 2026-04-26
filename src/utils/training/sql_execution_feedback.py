"""Shared SQL execution feedback formatting for SDPO teachers."""

from __future__ import annotations

import json
import os
import sqlite3
import time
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

    row_limit = _cfg_int("preview_row_limit", preview_row_limit)
    cell_limit = _cfg_int("preview_cell_limit", preview_cell_limit)
    deadline = time.monotonic() + get_execution_timeout_seconds()
    conn = sqlite3.connect(db_path)
    try:
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
        cursor = conn.cursor()
        cursor.execute(sql)
        preview_rows = cursor.fetchmany(row_limit)

        try:
            count_cursor = conn.cursor()
            count_cursor.execute(f"SELECT COUNT(*) FROM ({sql}) AS _sdpo_count_subquery")
            row_count = int((count_cursor.fetchone() or [0])[0] or 0)
        except Exception as count_exc:
            if _is_sqlite_timeout(count_exc):
                return {"status": "TIMEOUT"}
            row_count = len(preview_rows)
            while True:
                rows = cursor.fetchmany(1024)
                if not rows:
                    break
                row_count += len(rows)

        return {
            "status": "EXEC_EMPTY" if row_count == 0 else "EXEC_OK",
            "row_count": row_count,
            "preview": summarize_sql_rows(preview_rows, cell_limit),
            "preview_row_limit": row_limit,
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
        return "Status: INVALID_SQL_FORMAT\nExecution score: -1.0\nUnable to parse a valid SQL answer from the rollout output."
    if status == "NO_SQL":
        return "Status: NO_SQL\nExecution score: -1.0\nNo SQL provided."
    if status == "DB_MISSING":
        return f"Status: DB_MISSING\nExecution score: -1.0\nDatabase file not found: {exec_result.get('db_path', '')}"
    if status == "TIMEOUT":
        return "Status: TIMEOUT\nExecution score: -1.0\nExecution timed out."
    if status == "EXEC_ERROR":
        return (
            "Status: EXEC_ERROR\n"
            "Execution score: -1.0\n"
            f"Error: {exec_result.get('error', 'Unknown execution error')}"
        )
    if status == "EXEC_EMPTY":
        return (
            "Status: EXEC_EMPTY\n"
            "Execution score: 1.0\n"
            "Row count: 0\n"
            "Important: query executed successfully but returned an empty result set."
        )
    if status == "EXEC_OK":
        row_count = int(exec_result.get("row_count", 0))
        preview = exec_result.get("preview", [])
        preview_limit = int(exec_result.get("preview_row_limit", len(preview)))
        truncated = "Yes" if row_count > preview_limit else "No"
        preview_text = json.dumps(preview, ensure_ascii=False)
        return (
            "Status: EXEC_OK\n"
            "Execution score: 1.0\n"
            f"Row count: {row_count}\n"
            f"Preview rows: first {len(preview)} of {row_count}\n"
            f"Result truncated: {truncated}\n"
            f"Preview: {preview_text}"
        )
    return f"Status: {status}\nExecution score: -1.0\nUnknown execution status."


def format_sql_execution_result(db_path: str, sql: str) -> str:
    return format_exec_result(execute_sql_for_feedback(db_path=db_path, sql=sql))
