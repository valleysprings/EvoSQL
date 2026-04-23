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
    del data_source, solution_str, ground_truth, extra_info, kwargs
    return {
        "score": 0.0,
        "acc": 0.0,
    }
