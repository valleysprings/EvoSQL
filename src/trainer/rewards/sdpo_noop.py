"""No-op scorer for SDPO stages that only need static teacher conditioning."""

from __future__ import annotations

import os
import sqlite3
import time
from typing import Any, Dict, Optional, Tuple

from prompt.sdpo import (
    SDPO_STAGE2_GT_EXEC_TEACHER_BLOCK_TEMPLATE,
    SDPO_STAGE2_GT_TEACHER_BLOCK_TEMPLATE,
)
from trainer.rewards.single_turn import extract_solution, validate_response_structure
from utils.parser.llm import extract_sql_from_response, extract_sql_from_response_fallback
from utils.training.sql_execution_feedback import format_sql_execution_result, get_execution_timeout_seconds, normalize_sql


_STAGE2_EXEC_HEADER = SDPO_STAGE2_GT_EXEC_TEACHER_BLOCK_TEMPLATE.format(gold_execution_result="").strip()


def _strip_teacher_header(block: str) -> str:
    lines = str(block or "").strip().splitlines()
    if lines and lines[0].startswith("## Teacher-Only"):
        return "\n".join(lines[1:]).strip()
    return str(block or "").strip()


def _extract_validation_sql(solution_str: str) -> Tuple[Optional[str], bool]:
    answer_text, _think_text, processed = extract_solution(solution_str or "")
    pred_sql, format_correct = validate_response_structure(answer_text, processed)
    if pred_sql:
        return normalize_sql(pred_sql), format_correct

    fallback_sql = extract_sql_from_response(solution_str or "") or extract_sql_from_response_fallback(solution_str or "")
    if fallback_sql:
        return normalize_sql(fallback_sql), False

    return None, False


def _resolve_db_path(data_source: str, ground_truth: Dict[str, str], extra_info: Dict[str, Any]) -> str:
    db_path = str(extra_info.get("db_path", "") or "")
    if db_path:
        return db_path

    db_id = str(ground_truth.get("db_id", "") or "").strip()
    if not db_id:
        return ""

    candidates: list[str] = []
    if data_source == "sdpo_seed_bird":
        candidates.extend(
            [
                os.path.join("data", "BIRD", "train", "train_databases", db_id, f"{db_id}.sqlite"),
                os.path.join("data", "BIRD", "dev", "dev_databases", db_id, f"{db_id}.sqlite"),
            ]
        )
    elif data_source == "sdpo_seed_spider":
        candidates.extend(
            [
                os.path.join("data", "Spider", "database", db_id, f"{db_id}.sqlite"),
                os.path.join("data", "Spider", "dev_databases", db_id, f"{db_id}.sqlite"),
            ]
        )
    elif data_source == "sdpo_seed_synsql":
        candidates.append(os.path.join("data", "SynSQL-2.5M", "databases", db_id, f"{db_id}.sqlite"))

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return ""


def _execute_for_ex(db_path: str, sql: str) -> Dict[str, Any]:
    sql = normalize_sql(sql)
    if not sql:
        return {"status": "NO_SQL", "rows": None}
    if not db_path or not os.path.isfile(db_path):
        return {"status": "DB_MISSING", "rows": None}

    deadline = time.monotonic() + get_execution_timeout_seconds()
    conn = sqlite3.connect(db_path)
    conn.text_factory = lambda b: b.decode(errors="ignore")
    try:
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        return {"status": "EXEC_OK", "rows": rows}
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            return {"status": "TIMEOUT", "rows": None, "error": str(exc)}
        return {"status": "EXEC_ERROR", "rows": None, "error": str(exc)}
    except Exception as exc:  # pragma: no cover - defensive
        return {"status": "EXEC_ERROR", "rows": None, "error": str(exc)}
    finally:
        conn.close()


def _rows_match(pred_rows: list[Any], gold_rows: list[Any], order_matters: bool) -> bool:
    if order_matters:
        return pred_rows == gold_rows
    try:
        return set(pred_rows) == set(gold_rows) and len(pred_rows) == len(gold_rows)
    except TypeError:
        return sorted(map(repr, pred_rows)) == sorted(map(repr, gold_rows)) and len(pred_rows) == len(gold_rows)


def _compute_validation_ex(
    data_source: str,
    solution_str: str,
    gold_sql: str,
    ground_truth: Dict[str, str],
    extra_info: Dict[str, Any],
) -> Dict[str, Any]:
    db_path = _resolve_db_path(data_source, ground_truth, extra_info)
    pred_sql, format_correct = _extract_validation_sql(solution_str)
    if not db_path:
        return {
            "score": 0.0,
            "acc": 0.0,
            "pred_sql": pred_sql or "",
            "format_correct": format_correct,
            "exec_status": "MISSING_DB_PATH",
        }
    if not gold_sql:
        return {
            "score": 0.0,
            "acc": 0.0,
            "pred_sql": pred_sql or "",
            "format_correct": format_correct,
            "exec_status": "MISSING_GOLD_SQL",
        }
    if not pred_sql:
        return {
            "score": 0.0,
            "acc": 0.0,
            "pred_sql": "",
            "format_correct": False,
            "exec_status": "INVALID_SQL_FORMAT",
        }

    gold_result = _execute_for_ex(db_path, gold_sql)
    if gold_result["status"] != "EXEC_OK":
        exec_status = "Gold Error" if gold_result["status"] == "EXEC_ERROR" else gold_result["status"]
        acc = 0.0
    else:
        pred_result = _execute_for_ex(db_path, pred_sql)
        if pred_result["status"] == "EXEC_OK":
            order_matters = "order by" in gold_sql.lower()
            exec_status = (
                "Match"
                if _rows_match(pred_result["rows"], gold_result["rows"], order_matters=order_matters)
                else "Mismatch"
            )
            acc = 1.0 if exec_status == "Match" else 0.0
        elif pred_result["status"] == "TIMEOUT":
            exec_status = "TIMEOUT"
            acc = 0.0
        else:
            exec_status = "Unexecutable"
            acc = 0.0

    return {
        "score": acc,
        "acc": acc,
        "pred_sql": pred_sql,
        "format_correct": format_correct,
        "exec_status": exec_status,
    }


def compute_score(
    data_source: str = None,
    solution_str: str = None,
    ground_truth: Dict[str, str] = None,
    extra_info: Dict[str, Any] = None,
    **kwargs,
) -> Dict[str, Any]:
    del kwargs
    extra_info = extra_info or {}
    ground_truth = ground_truth or {}

    gold_sql = normalize_sql(ground_truth.get("sql", ""))
    gt_block = ""
    if gold_sql:
        gt_block = SDPO_STAGE2_GT_TEACHER_BLOCK_TEMPLATE.format(gold_sql=gold_sql).strip()

    gt_exec_result = _strip_teacher_header(str(extra_info.get("stage2_teacher_gt_exec_block", "")).strip())
    if (not gt_exec_result or gt_exec_result == _STAGE2_EXEC_HEADER) and gold_sql:
        gold_execution_result = format_sql_execution_result(
            db_path=str(extra_info.get("db_path", "")),
            sql=gold_sql,
        )
        gt_exec_result = gold_execution_result

    gt_exec_block = ""
    if gt_exec_result:
        gt_exec_block = SDPO_STAGE2_GT_EXEC_TEACHER_BLOCK_TEMPLATE.format(gold_execution_result=gt_exec_result).strip()

    feedback_parts = [
        gt_block,
        gt_exec_block,
    ]
    feedback = "\n\n".join(part for part in feedback_parts if part)

    if bool(extra_info.get("validate", False)):
        val_result = _compute_validation_ex(data_source or "", solution_str or "", gold_sql, ground_truth, extra_info)
        val_result["feedback"] = feedback
        return val_result

    return {
        "score": 0.0,
        "acc": 0.0,
        "feedback": feedback,
    }
