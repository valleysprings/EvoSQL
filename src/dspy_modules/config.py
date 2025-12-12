"""
DSPy Configuration for SQL-R2 Prompt Optimization

Supports both OpenAI API and local vLLM backend.
"""

import dspy
from dataclasses import dataclass
from typing import Optional
import os


@dataclass
class DSPyConfig:
    """Configuration for DSPy optimization"""
    # LLM settings
    model_name: str = "openai/gpt-4o-mini"
    api_base: Optional[str] = None  # For vLLM: "http://localhost:8000/v1"
    api_key: Optional[str] = None

    # Generation settings
    temperature: float = 0.7
    max_tokens: int = 2048

    # Optimization settings
    max_bootstrapped_demos: int = 4
    max_labeled_demos: int = 8

    # Paths
    db_base_path: str = "databases"
    train_data_path: str = "data/train.parquet"


def get_default_config() -> DSPyConfig:
    """Get default configuration"""
    return DSPyConfig()


def configure_dspy(config: Optional[DSPyConfig] = None) -> dspy.LM:
    """
    Configure DSPy with the specified settings.

    Args:
        config: DSPyConfig instance, or None to use defaults

    Returns:
        Configured LM instance
    """
    if config is None:
        config = get_default_config()

    # Build LM kwargs
    lm_kwargs = {
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }

    if config.api_base:
        lm_kwargs["api_base"] = config.api_base

    if config.api_key:
        lm_kwargs["api_key"] = config.api_key
    elif os.environ.get("OPENAI_API_KEY"):
        lm_kwargs["api_key"] = os.environ["OPENAI_API_KEY"]

    # Create LM
    lm = dspy.LM(config.model_name, **lm_kwargs)
    dspy.configure(lm=lm)

    return lm


def configure_vllm(
    model_path: str,
    api_base: str = "http://localhost:8000/v1",
    temperature: float = 0.7,
    max_tokens: int = 2048
) -> dspy.LM:
    """
    Configure DSPy to use local vLLM server.

    Args:
        model_path: Path or name of the model (e.g., "Qwen/Qwen2.5-7B-Instruct")
        api_base: vLLM server URL
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate

    Returns:
        Configured LM instance

    Example:
        >>> lm = configure_vllm("Qwen/Qwen2.5-7B-Instruct")
        >>> # Now DSPy modules will use the local vLLM server
    """
    lm = dspy.LM(
        f"openai/{model_path}",
        api_base=api_base,
        api_key="EMPTY",  # vLLM doesn't need real key
        temperature=temperature,
        max_tokens=max_tokens
    )
    dspy.configure(lm=lm)
    return lm
