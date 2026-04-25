"""Online stage-1 execution teacher for KL-only two-stage SDPO training."""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any, Dict, Optional, Tuple

try:
    from func_timeout import FunctionTimedOut, func_timeout
except ImportError:  # pragma: no cover - dependency may be absent in lightweight envs
    FunctionTimedOut = TimeoutError

    def func_timeout(timeout: float, func, args=(), kwargs=None):
        del timeout
        if kwargs is None:
            kwargs = {}
        return func(*args, **kwargs)

from prompt.sdpo import SDPO_STAGE1_EXEC_TEACHER_BLOCK_TEMPLATE
from trainer.rewards.single_turn import extract_solution, validate_response_structure


def normalize_sql(sql: str) -> str:
    return " ".join((sql or "").strip().split())


def extract_pred_sql(solution_str: str) -> Tuple[Optional[str], bool]:
    answer_text, _think_text, processed = extract_solution(solution_str)
    pred_sql, format_correct = validate_response_structure(answer_text, processed)
    if pred_sql:
        pred_sql = normalize_sql(pred_sql)
    return pred_sql, format_correct


def _execute_sql(db_path: str, sql: str) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        return {
            "status": "EXEC_OK",
            "row_count": len(rows),
            "preview": rows[:3],
        }
    except Exception as exc:
        return {
            "status": "EXEC_ERROR",
            "row_count": 0,
            "preview": [],
            "error": str(exc),
        }
    finally:
        conn.close()


def _format_exec_result(exec_result: Dict[str, Any]) -> str:
    status = exec_result.get("status", "UNKNOWN")
    if status == "INVALID_SQL_FORMAT":
        return "Status: INVALID_SQL_FORMAT\nExecution score: -1.0\nUnable to parse a valid SQL answer from the rollout output."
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

    row_count = int(exec_result.get("row_count", 0))
    preview = json.dumps(exec_result.get("preview", []), ensure_ascii=False)
    return (
        "Status: EXEC_OK\n"
        "Execution score: 1.0\n"
        f"Row count: {row_count}\n"
        f"Preview: {preview}"
    )


def compute_score(
    data_source: str = None,
    solution_str: str = None,
    ground_truth: Dict[str, str] = None,
    extra_info: Dict[str, Any] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Return neutral scalar reward plus a teacher-only execution block."""
    del data_source, ground_truth, kwargs

    extra_info = extra_info or {}
    db_path = extra_info.get("db_path")

    pred_sql, format_correct = extract_pred_sql(solution_str or "")
    if not format_correct or not pred_sql:
        exec_result = {"status": "INVALID_SQL_FORMAT"}
    elif not db_path or not os.path.isfile(db_path):
        exec_result = {"status": "DB_MISSING", "db_path": db_path or ""}
    else:
        try:
            exec_result = func_timeout(
                timeout=30,
                func=_execute_sql,
                args=(db_path, pred_sql),
            )
        except FunctionTimedOut:
            exec_result = {"status": "TIMEOUT"}
        except Exception as exc:  # pragma: no cover - defensive
            exec_result = {"status": "EXEC_ERROR", "error": str(exc)}

    world_model_exec_block = SDPO_STAGE1_EXEC_TEACHER_BLOCK_TEMPLATE.format(
        execution_result=_format_exec_result(exec_result)
    ).strip()

    return {
        "score": 0.0,
        "acc": 0.0,
        "feedback": world_model_exec_block,
        "pred_sql": pred_sql or "",
        "format_correct": format_correct,
        "world_model_exec_block": world_model_exec_block,
        "world_model_exec_status": exec_result.get("status", "UNKNOWN"),
    }
