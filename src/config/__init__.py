"""
Centralized configuration for LLM and SQL execution.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from vllm import LLM


# Default config path
CONFIG_DIR = Path(__file__).parent
DEFAULT_CONFIG_PATH = CONFIG_DIR / "llm_config.yaml"


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file. If None, uses default.

    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config


def get_vllm_config(config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Get vLLM engine configuration.

    Args:
        config: Full config dict. If None, loads from default file.

    Returns:
        Dict of vLLM parameters.
    """
    if config is None:
        config = load_config()

    return config.get('vllm', {})


def get_generation_config(config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Get generation sampling parameters.

    Args:
        config: Full config dict. If None, loads from default file.

    Returns:
        Dict of generation parameters.
    """
    if config is None:
        config = load_config()

    return config.get('generation', {})


def get_sql_execution_config(config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Get SQL execution settings.

    Args:
        config: Full config dict. If None, loads from default file.

    Returns:
        Dict of SQL execution parameters.
    """
    if config is None:
        config = load_config()

    return config.get('sql_execution', {})


def create_llm(
    model_name: str,
    tp_size: int = 1,
    dtype: str = "bfloat16",
    seed: int = 42,
    config: Optional[Dict] = None,
    **override_kwargs
) -> LLM:
    """
    Create vLLM engine with centralized configuration.

    Args:
        model_name: Path to model.
        tp_size: Tensor parallel size.
        dtype: Model dtype.
        seed: Random seed.
        config: Config dict. If None, loads from default file.
        **override_kwargs: Override any config parameters.

    Returns:
        Configured LLM instance.
    """
    vllm_config = get_vllm_config(config)

    # Build LLM kwargs from config
    llm_kwargs = {
        'model': model_name,
        'dtype': dtype,
        'tensor_parallel_size': tp_size,
        'seed': seed,
        # From config file
        'max_model_len': vllm_config.get('max_model_len', 32768),
        'gpu_memory_utilization': vllm_config.get('gpu_memory_utilization', 0.92),
        'swap_space': vllm_config.get('swap_space', 42),
        'enforce_eager': vllm_config.get('enforce_eager', True),
        'disable_custom_all_reduce': vllm_config.get('disable_custom_all_reduce', True),
        'trust_remote_code': vllm_config.get('trust_remote_code', True),
    }

    # Apply overrides
    llm_kwargs.update(override_kwargs)

    return LLM(**llm_kwargs)


# Global config instance (lazy loaded)
_global_config = None


def get_config() -> Dict[str, Any]:
    """Get global config instance (cached)."""
    global _global_config
    if _global_config is None:
        _global_config = load_config()
    return _global_config
