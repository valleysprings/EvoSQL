"""SQLR1-style reward for GRPO text-to-SQL training."""

from __future__ import annotations

from typing import Any, Dict

from trainer.rewards.single_turn import compute_score as _sqlr1_compute_score


def compute_score(
    data_source: str = None,
    solution_str: str = None,
    ground_truth: Dict[str, str] = None,
    extra_info: Dict[str, Any] = None,
    **kwargs,
) -> float:
    """Delegate to the original SQLR1/single-turn reward."""
    return _sqlr1_compute_score(
        data_source=data_source or "",
        solution_str=solution_str or "",
        ground_truth=ground_truth or {},
        extra_info=extra_info or {},
        **kwargs,
    )
