"""No-op scorer for SDPO stages that only need static teacher conditioning."""

from __future__ import annotations

from typing import Any, Dict


def compute_score(
    data_source: str = None,
    solution_str: str = None,
    ground_truth: Dict[str, str] = None,
    extra_info: Dict[str, Any] = None,
    **kwargs,
) -> Dict[str, Any]:
    del data_source, solution_str, ground_truth, kwargs
    extra_info = extra_info or {}
    feedback_parts = [
        str(extra_info.get("stage2_teacher_gt_block", "")).strip(),
        str(extra_info.get("stage2_teacher_gt_exec_block", "")).strip(),
    ]
    feedback = "\n\n".join(part for part in feedback_parts if part)
    return {
        "score": 0.0,
        "acc": 0.0,
        "feedback": feedback,
    }
