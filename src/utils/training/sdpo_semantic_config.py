"""Config loader for SDPO semantic behavior."""

from __future__ import annotations

import os
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_SDPO_SEMANTIC_CONFIG: Dict[str, Any] = {
    "sdpo": {
        "semantic": {
            "execution_feedback": {
                "timeout_seconds": 30,
                "preview_row_limit": 10,
                "preview_cell_limit": 160,
                "max_tokens": 250,
                "tokenizer": "models/qwen2.5-coder-3b",
            },
        },
    },
}


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "sdpo.yaml"


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _normalize_sdpo_root(config: Dict[str, Any]) -> Dict[str, Any]:
    if "sdpo" in config and isinstance(config["sdpo"], dict):
        return config
    return {"sdpo": config}


@lru_cache(maxsize=4)
def load_sdpo_semantic_config(config_path: str | None = None) -> Dict[str, Any]:
    path = Path(config_path or os.environ.get("SDPO_SEMANTIC_CONFIG", _default_config_path()))
    if not path.is_file():
        return deepcopy(DEFAULT_SDPO_SEMANTIC_CONFIG)

    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        return deepcopy(DEFAULT_SDPO_SEMANTIC_CONFIG)
    return _deep_update(DEFAULT_SDPO_SEMANTIC_CONFIG, _normalize_sdpo_root(loaded))


def get_execution_feedback_config() -> Dict[str, Any]:
    cfg = load_sdpo_semantic_config().get("sdpo", {}).get("semantic", {}).get("execution_feedback", {})
    defaults = DEFAULT_SDPO_SEMANTIC_CONFIG["sdpo"]["semantic"]["execution_feedback"]
    return {
        "timeout_seconds": _positive_int(cfg.get("timeout_seconds"), defaults["timeout_seconds"]),
        "preview_row_limit": _positive_int(cfg.get("preview_row_limit"), defaults["preview_row_limit"]),
        "preview_cell_limit": _positive_int(cfg.get("preview_cell_limit"), defaults["preview_cell_limit"]),
        "max_tokens": _positive_int(
            os.environ.get("SDPO_EXEC_FEEDBACK_MAX_TOKENS", cfg.get("max_tokens")),
            defaults["max_tokens"],
        ),
        "tokenizer": str(
            os.environ.get("SDPO_EXEC_FEEDBACK_TOKENIZER", cfg.get("tokenizer", defaults["tokenizer"]))
        ),
    }
