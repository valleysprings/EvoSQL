"""Static privileged teacher for two-direction SDPO elicit training."""

from __future__ import annotations

import os
import json
import re
from typing import Any, Dict, Iterable

from prompt.sdpo import (
    DEDUCTION_TEACHER_BLOCK_TEMPLATE,
    INDUCTION_TEACHER_BLOCK_TEMPLATE,
)
from trainer.rewards.sdpo_noop import _compute_validation_ex, _extract_validation_sql
from utils.training.sql_execution_feedback import format_sql_execution_result, normalize_sql


_GT_EXEC_HEADER = DEDUCTION_TEACHER_BLOCK_TEMPLATE.format(execution_result="").strip()
_GT_QUERY_HEADER = INDUCTION_TEACHER_BLOCK_TEMPLATE.format(gold_sql="").strip()


def _strip_teacher_header(block: str) -> str:
    lines = str(block or "").strip().splitlines()
    if lines and lines[0].startswith("## Teacher-Only"):
        return "\n".join(lines[1:]).strip()
    return str(block or "").strip()


def _resolve_stage() -> str:
    role = os.environ.get("SDPO_STAGE_ROLE", "").strip().lower()
    return role


def _extract_json_string_field(text: str, field_name: str) -> str:
    text = str(text or "").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return str(parsed.get(field_name, "") or "").strip()
    except json.JSONDecodeError:
        pass

    pattern = re.compile(rf'"{re.escape(field_name)}"\s*:\s*"')
    match = pattern.search(text)
    if match is None:
        return ""
    value_start = match.end()
    escaped = False
    chars: list[str] = []
    for char in text[value_start:]:
        if escaped:
            chars.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            return "".join(chars).strip()
        else:
            chars.append(char)
    return ""


def _iter_json_objects(text: str) -> Iterable[Any]:
    text = str(text or "")
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        yield obj


def _extract_json_field(text: str, field_name: str) -> tuple[Any, bool]:
    objects = [obj for obj in _iter_json_objects(text) if isinstance(obj, dict)]
    for obj in reversed(objects):
        if field_name in obj:
            return obj.get(field_name), True
    return "", False


def _canonical_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _canonical_jsonable(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical_jsonable(item) for item in value]
    if isinstance(value, float):
        return round(value, 10)
    return value


def _parse_execution_result(value: Any) -> tuple[Any, bool]:
    if isinstance(value, (dict, list)):
        return _canonical_jsonable(value), True
    text = str(value or "").strip()
    if not text:
        return "", False
    try:
        return _canonical_jsonable(json.loads(text)), True
    except json.JSONDecodeError:
        return re.sub(r"\s+", " ", text), False


def _execution_result_acc(pred_value: Any, gold_text: str) -> tuple[float, bool]:
    pred_norm, pred_json_ok = _parse_execution_result(pred_value)
    gold_norm, gold_json_ok = _parse_execution_result(gold_text)
    if pred_json_ok and gold_json_ok:
        return (1.0 if pred_norm == gold_norm else 0.0), True
    return (1.0 if str(pred_norm).strip() == str(gold_norm).strip() and str(pred_norm).strip() else 0.0), pred_json_ok


def _compute_validation_metrics(
    data_source: str,
    solution_str: str,
    gold_sql: str,
    ground_truth: Dict[str, str],
    extra_info: Dict[str, Any],
) -> Dict[str, Any]:
    stage = _resolve_stage()
    validation_label = str(extra_info.get("validation_label", "") or "")
    validate_as_sql = stage == "induction" or validation_label == "elicit"
    field_name = "sql" if validate_as_sql else "execution_result"

    if stage == "deduction" and not validate_as_sql:
        pred_exec_result, json_field_found = _extract_json_field(solution_str or "", "execution_result")
        if not json_field_found:
            pred_exec_result, json_field_found = _extract_json_field(solution_str or "", "execution_result_sketch")
        gt_exec_result = _strip_teacher_header(str(extra_info.get("stage1_teacher_gt_exec_block", "")).strip())
        if (not gt_exec_result or gt_exec_result == _GT_EXEC_HEADER) and gold_sql:
            gt_exec_result = format_sql_execution_result(
                db_path=str(extra_info.get("db_path", "")),
                sql=gold_sql,
            )
        span_acc, json_format_correct = _execution_result_acc(pred_exec_result, gt_exec_result)
        return {
            "score": span_acc,
            "acc": span_acc,
            "span_acc": span_acc,
            "json_field_acc": span_acc,
            "json_field_found": bool(json_field_found),
            "json_format_correct": bool(json_format_correct),
            "sdpo_val_field": field_name,
            "validation_label": validation_label,
        }

    json_sql = _extract_json_string_field(solution_str or "", "sql")
    if json_sql:
        pred_sql = normalize_sql(json_sql)
        sql_format_correct = True
    else:
        pred_sql, sql_format_correct = _extract_validation_sql(solution_str or "")

    validation_solution = solution_str or ""
    if pred_sql:
        validation_solution = f"```sql\n{pred_sql}\n```"
    downstream = _compute_validation_ex(
        data_source=data_source,
        solution_str=validation_solution,
        gold_sql=gold_sql,
        ground_truth=ground_truth,
        extra_info=extra_info,
    ) if pred_sql else {
        "score": 0.0,
        "acc": 0.0,
        "pred_sql": "",
        "format_correct": sql_format_correct,
        "exec_status": "NO_SQL_FOR_DOWNSTREAM",
    }

    downstream_acc = float(downstream.get("acc", 0.0))
    json_field_found = bool(json_sql)
    return {
        "score": downstream_acc,
        "acc": downstream_acc,
        "span_acc": downstream_acc,
        "json_field_acc": downstream_acc,
        "json_field_found": json_field_found,
        "json_format_correct": bool(sql_format_correct),
        "downstream_exec_acc": downstream_acc,
        "downstream_exec_status": downstream.get("exec_status", ""),
        "downstream_pred_sql": downstream.get("pred_sql", pred_sql or ""),
        "downstream_sql_format_correct": bool(downstream.get("format_correct", sql_format_correct)),
        "sdpo_val_field": field_name,
        "validation_label": validation_label,
    }


def compute_score(
    data_source: str = None,
    solution_str: str = None,
    ground_truth: Dict[str, str] = None,
    extra_info: Dict[str, Any] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Return neutral scalar reward plus the stage-specific privileged block."""
    del kwargs
    extra_info = extra_info or {}
    ground_truth = ground_truth or {}

    stage = _resolve_stage()
    gold_sql = normalize_sql(ground_truth.get("sql", ""))

    gt_exec_result = _strip_teacher_header(
        str(
            extra_info.get("stage1_teacher_gt_exec_block", "")
        ).strip()
    )

    if (not gt_exec_result or gt_exec_result == _GT_EXEC_HEADER) and gold_sql:
        gt_exec_result = format_sql_execution_result(
            db_path=str(extra_info.get("db_path", "")),
            sql=gold_sql,
        )

    gt_exec_block = ""
    if gt_exec_result:
        gt_exec_block = DEDUCTION_TEACHER_BLOCK_TEMPLATE.format(
            execution_result=gt_exec_result
        ).strip()

    gt_query_body = _strip_teacher_header(
        str(
            extra_info.get("stage2_teacher_gt_query_block", "")
        ).strip()
    )
    if (not gt_query_body or gt_query_body == _GT_QUERY_HEADER) and gold_sql:
        gt_query_body = f"```sql\n{gold_sql}\n```"

    gt_query_block = ""
    if gt_query_body:
        if gt_query_body.startswith("```"):
            gt_query_block = "## Teacher-Only Privileged Gold SQL\n" + gt_query_body
        else:
            gt_query_block = INDUCTION_TEACHER_BLOCK_TEMPLATE.format(gold_sql=gt_query_body).strip()

    if stage == "induction":
        feedback = gt_query_block
    else:
        feedback = gt_exec_block

    if bool(extra_info.get("validate", False)):
        val_result = _compute_validation_metrics(
            data_source=data_source or "",
            solution_str=solution_str or "",
            gold_sql=gold_sql,
            ground_truth=ground_truth,
            extra_info=extra_info,
        )
        val_result["feedback"] = feedback
        val_result["sdpo_stage"] = stage
        val_result["gt_exec_block"] = gt_exec_block
        val_result["gt_query_block"] = gt_query_block
        return val_result

    return {
        "score": 0.0,
        "acc": 0.0,
        "feedback": feedback,
        "sdpo_stage": stage,
        "gt_exec_block": gt_exec_block,
        "gt_query_block": gt_query_block,
    }
