"""Online stage-1 execution teacher for KL-only two-stage SDPO training."""

from __future__ import annotations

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
from trainer.rewards.sdpo_noop import _compute_validation_ex
from trainer.rewards.single_turn import extract_solution, validate_response_structure
from utils.training.sql_execution_feedback import (
    execute_sql_for_feedback,
    format_exec_result,
    get_execution_timeout_seconds,
    normalize_sql,
)


def extract_pred_sql(solution_str: str) -> Tuple[Optional[str], bool]:
    answer_text, _think_text, processed = extract_solution(solution_str)
    pred_sql, format_correct = validate_response_structure(answer_text, processed)
    if pred_sql:
        pred_sql = normalize_sql(pred_sql)
    return pred_sql, format_correct


_execute_sql = execute_sql_for_feedback
_format_exec_result = format_exec_result


def compute_score(
    data_source: str = None,
    solution_str: str = None,
    ground_truth: Dict[str, str] = None,
    extra_info: Dict[str, Any] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Return neutral scalar reward plus a teacher-only execution block."""
    del kwargs

    extra_info = extra_info or {}
    ground_truth = ground_truth or {}
    db_path = extra_info.get("db_path")

    pred_sql, format_correct = extract_pred_sql(solution_str or "")
    if not format_correct or not pred_sql:
        exec_result = {"status": "INVALID_SQL_FORMAT"}
    else:
        try:
            exec_result = func_timeout(
                timeout=get_execution_timeout_seconds(),
                func=execute_sql_for_feedback,
                args=(db_path, pred_sql),
            )
        except FunctionTimedOut:
            exec_result = {"status": "TIMEOUT"}
        except Exception as exc:  # pragma: no cover - defensive
            exec_result = {"status": "EXEC_ERROR", "error": str(exc)}

    world_model_exec_block = SDPO_STAGE1_EXEC_TEACHER_BLOCK_TEMPLATE.format(
        execution_result=_format_exec_result(exec_result)
    ).strip()

    if bool(extra_info.get("validate", False)):
        gold_sql = normalize_sql(ground_truth.get("sql", ""))
        val_result = _compute_validation_ex(
            data_source or "",
            solution_str or "",
            gold_sql,
            ground_truth,
            extra_info,
        )
        val_result["feedback"] = world_model_exec_block
        val_result["world_model_exec_block"] = world_model_exec_block
        val_result["world_model_exec_status"] = exec_result.get("status", "UNKNOWN")
        return val_result

    return {
        "score": 0.0,
        "acc": 0.0,
        "feedback": world_model_exec_block,
        "pred_sql": pred_sql or "",
        "format_correct": format_correct,
        "world_model_exec_block": world_model_exec_block,
        "world_model_exec_status": exec_result.get("status", "UNKNOWN"),
    }
