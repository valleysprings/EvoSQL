"""
Centralized configuration for LLM and SQL execution.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from vllm import LLM

# Load .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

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

    # Expand environment variables in openai config
    if 'openai' in config:
        for key in ['api_base', 'api_key', 'model']:
            if key in config['openai']:
                val = config['openai'][key]
                if isinstance(val, str) and val.startswith('${') and val.endswith('}'):
                    env_var = val[2:-1]
                    config['openai'][key] = os.getenv(env_var, val)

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

    gen_config = config.get('generation', {}).copy()

    # Apply enable_thinking override from command line
    if _enable_thinking_override is not None:
        if 'chat_template_kwargs' not in gen_config:
            gen_config['chat_template_kwargs'] = {}
        gen_config['chat_template_kwargs']['enable_thinking'] = _enable_thinking_override

    return gen_config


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

    return config.get('sql_execution', )


class OpenAILLMWrapper:
    """Wrapper to make OpenAI API compatible with vLLM interface."""

    def __init__(self, api_base: str, api_key: str, model: str, verify_ssl: bool = False):
        from openai import OpenAI
        import httpx

        self.client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            http_client=httpx.Client(verify=verify_ssl)
        )
        self.model = model

    def generate(self, prompts, sampling_params):
        """Generate responses compatible with vLLM output format."""
        from vllm.outputs import RequestOutput, CompletionOutput

        results = []
        for prompt in prompts:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=sampling_params.temperature,
                max_tokens=sampling_params.max_tokens,
                n=sampling_params.n,
            )

            outputs = [
                CompletionOutput(
                    index=i,
                    text=choice.message.content,
                    token_ids=[],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=choice.finish_reason,
                )
                for i, choice in enumerate(response.choices)
            ]

            results.append(RequestOutput(
                request_id=str(id(prompt)),
                prompt=prompt,
                prompt_token_ids=[],
                prompt_logprobs=None,
                outputs=outputs,
                finished=True,
            ))

        return results


def create_llm(
    model_name: str,
    tp_size: int = 1,
    dtype: str = "bfloat16",
    seed: int = 42,
    config: Optional[Dict] = None,
    **override_kwargs
):
    """
    Create LLM engine (vLLM or OpenAI) based on configuration.

    Args:
        model_name: Path to model (ignored for OpenAI backend).
        tp_size: Tensor parallel size.
        dtype: Model dtype.
        seed: Random seed.
        config: Config dict. If None, loads from default file.
        **override_kwargs: Override any config parameters.

    Returns:
        Configured LLM instance (vLLM or OpenAI wrapper).
    """
    if config is None:
        config = load_config()

    backend = config.get('backend', 'vllm')

    if backend == 'openai':
        openai_config = config.get('openai', {})
        return OpenAILLMWrapper(
            api_base=openai_config.get('api_base'),
            api_key=openai_config.get('api_key'),
            model=openai_config.get('model'),
            verify_ssl=openai_config.get('verify_ssl', False),
        )
    else:
        vllm_config = get_vllm_config(config)
        llm_kwargs = {
            'model': model_name,
            'dtype': dtype,
            'tensor_parallel_size': tp_size,
            'seed': seed,
            'max_model_len': vllm_config.get('max_model_len', 32768),
            'gpu_memory_utilization': vllm_config.get('gpu_memory_utilization', 0.92),
            'swap_space': vllm_config.get('swap_space', 42),
            'enforce_eager': vllm_config.get('enforce_eager', True),
            'disable_custom_all_reduce': vllm_config.get('disable_custom_all_reduce', True),
            'trust_remote_code': vllm_config.get('trust_remote_code', True),
        }
        llm_kwargs.update(override_kwargs)
        return LLM(**llm_kwargs)


# Global config instance (lazy loaded)
_global_config = None
_enable_thinking_override = None


def set_enable_thinking_override(value: Optional[bool]):
    """Set global enable_thinking override from command line args."""
    global _enable_thinking_override
    _enable_thinking_override = value


def get_config() -> Dict[str, Any]:
    """Get global config instance (cached)."""
    global _global_config
    if _global_config is None:
        _global_config = load_config()
    return _global_config
