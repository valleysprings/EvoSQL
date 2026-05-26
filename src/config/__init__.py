"""
Centralized configuration for LLM and SQL execution.
"""

import asyncio
import os
import sys
import time
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse

CONFIG_DIR = Path(__file__).parent
PROJECT_ROOT = CONFIG_DIR.parent.parent
DEFAULT_CONFIG_PATH = CONFIG_DIR / "llm_config.yaml"


def _load_env_file() -> None:
    """Load environment variables from .env with a stdlib fallback."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None

    candidate_paths = [
        Path.cwd() / ".env",
        PROJECT_ROOT / ".env",
    ]
    seen = set()

    for env_path in candidate_paths:
        env_path = env_path.resolve()
        if env_path in seen or not env_path.exists():
            continue
        seen.add(env_path)

        if load_dotenv is not None:
            load_dotenv(env_path, override=False)
            continue

        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()

            if not key or key in os.environ:
                continue

            if value and len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]

            os.environ[key] = value


_load_env_file()


@dataclass
class SamplingParams:
    """Fallback sampling params for non-vLLM backends."""

    n: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024


@dataclass
class CompletionOutput:
    index: int
    text: str
    token_ids: List[int]
    cumulative_logprob: Optional[float]
    logprobs: Optional[Dict[str, Any]]
    finish_reason: Optional[str]
    usage: Optional[Dict[str, int]] = None


@dataclass
class RequestOutput:
    request_id: str
    prompt: Any
    prompt_token_ids: List[int]
    prompt_logprobs: Optional[Any]
    outputs: List[CompletionOutput]
    finished: bool
    usage: Optional[Dict[str, int]] = None


class _OpenAIProgressReporter:
    """Lightweight progress reporting for async OpenAI sub-requests."""

    def __init__(self, total: int, *, enabled: bool = True):
        self.total = total
        self.enabled = enabled and total > 1
        self.completed = 0
        self._bar = None
        self._last_emit = 0.0
        self._emit_every = max(1, total // 20)
        self._min_interval = 5.0

        if not self.enabled:
            return

        if sys.stderr.isatty():
            try:
                from tqdm import tqdm
                self._bar = tqdm(
                    total=total,
                    desc="OpenAI requests",
                    unit="req",
                    leave=True,
                    mininterval=0.5,
                    file=sys.stderr,
                )
            except Exception:
                self._bar = None

        if self._bar is None:
            print(f"[OpenAI] Progress: 0/{self.total} subrequests", flush=True)

    def update(self, n: int = 1):
        if not self.enabled:
            return

        self.completed += n
        if self._bar is not None:
            self._bar.update(n)
            return

        now = time.monotonic()
        should_emit = (
            self.completed >= self.total
            or self.completed % self._emit_every == 0
            or now - self._last_emit >= self._min_interval
        )
        if should_emit:
            print(f"[OpenAI] Progress: {self.completed}/{self.total} subrequests", flush=True)
            self._last_emit = now

    def close(self):
        if self._bar is not None:
            self._bar.close()


def _resolve_placeholder(value: Any) -> Any:
    """Resolve ${ENV_VAR} placeholders if present."""
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        return os.getenv(value[2:-1])
    return value


def _first_env(*keys: str) -> Optional[str]:
    for key in keys:
        value = os.getenv(key)
        if value:
            return value
    return None


def _env_float(key: str, default: float) -> float:
    value = os.getenv(key)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Expected float for {key}, got {value!r}") from exc


def _is_socks_proxy(proxy_url: Optional[str]) -> bool:
    if not proxy_url:
        return False
    scheme = urlparse(proxy_url).scheme.lower()
    return scheme.startswith("socks")


def _get_preferred_proxy() -> Optional[str]:
    """Prefer HTTP(S) proxies and avoid SOCKS envs that require extra deps."""
    explicit_proxy = _first_env("OPENAI_HTTP_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
    if explicit_proxy:
        return explicit_proxy

    fallback_proxy = _first_env("ALL_PROXY", "all_proxy")
    if fallback_proxy and not _is_socks_proxy(fallback_proxy):
        return fallback_proxy

    return None


def _build_httpx_client_kwargs(request_timeout: float, verify_ssl: bool) -> Dict[str, Any]:
    """Build httpx client kwargs that work with common local HTTP proxies."""
    kwargs: Dict[str, Any] = {
        "verify": verify_ssl,
        "timeout": request_timeout,
    }
    proxy = _get_preferred_proxy()
    if proxy:
        kwargs["proxy"] = proxy
        kwargs["trust_env"] = False
    return kwargs


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file. If None, uses default.

    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        config_path = os.getenv("LLM_CONFIG_PATH", str(DEFAULT_CONFIG_PATH))

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f) or {}

    backend_override = os.getenv("LLM_BACKEND")
    if backend_override:
        config['backend'] = backend_override

    if 'openai' in config:
        openai_config = config['openai']
        for key in ['api_base', 'api_key', 'model']:
            if key in openai_config:
                openai_config[key] = _resolve_placeholder(openai_config[key])

    return config


def get_backend(config: Optional[Dict] = None) -> str:
    if config is None:
        config = load_config()
    return config.get('backend', 'vllm')


def get_openai_config(config: Optional[Dict] = None) -> Dict[str, Any]:
    """Get OpenAI-compatible backend configuration with env fallbacks."""
    if config is None:
        config = load_config()

    raw_config = config.get('openai', {}).copy()
    return {
        'api_base': raw_config.get('api_base') or _first_env('OPENAI_API_BASE', 'OPENAI_ENDPOINT', 'OPENAI_BASE_URL'),
        'api_key': raw_config.get('api_key') or _first_env('OPENAI_API_KEY', 'OPENAI_KEY'),
        'model': raw_config.get('model') or _first_env('OPENAI_MODEL'),
        'verify_ssl': raw_config.get('verify_ssl', False),
        'max_concurrency': int(_first_env('OPENAI_MAX_CONCURRENCY') or raw_config.get('max_concurrency', 8)),
        'request_timeout': float(_first_env('OPENAI_REQUEST_TIMEOUT') or raw_config.get('request_timeout', 600)),
        'request_retries': int(_first_env('OPENAI_REQUEST_RETRIES') or raw_config.get('request_retries', 3)),
    }


def get_effective_model_name(model_name: Optional[str], config: Optional[Dict] = None) -> Optional[str]:
    """Return the actual model identifier used by the selected backend."""
    if model_name:
        return model_name
    if get_backend(config) == 'openai':
        return get_openai_config(config).get('model')
    return model_name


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

    return config.get('sql_execution', {})


class OpenAILLMWrapper:
    """Wrapper to make AsyncOpenAI chat completions compatible with vLLM outputs."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        verify_ssl: bool = False,
        max_concurrency: int = 8,
        request_timeout: float = 600,
        request_retries: int = 3,
    ):
        if not api_base:
            raise ValueError("OpenAI backend requires an endpoint in OPENAI_API_BASE or OPENAI_ENDPOINT.")
        if not api_key:
            raise ValueError("OpenAI backend requires an API key in OPENAI_API_KEY or OPENAI_KEY.")
        if not model:
            raise ValueError("OpenAI backend requires a model in OPENAI_MODEL or args.model.")

        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI backend requires the `openai` package. Install it with `pip install openai`."
            ) from exc

        try:
            import httpx
        except ImportError as exc:
            raise ImportError(
                "OpenAI backend requires the `httpx` package. Install it with `pip install httpx`."
            ) from exc

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=api_base,
            max_retries=0,
            http_client=httpx.AsyncClient(**_build_httpx_client_kwargs(request_timeout, verify_ssl)),
        )
        self.model = model
        self.max_concurrency = max(1, max_concurrency)
        self.request_timeout = request_timeout
        self.request_retries = max(1, request_retries)

    @staticmethod
    def _clone_sampling_params(sampling_params: Any, *, n: int) -> Any:
        """Keep the same sampling config while forcing OpenAI-compatible n=1 calls."""
        return SamplingParams(
            n=n,
            temperature=getattr(sampling_params, "temperature", 0.0),
            top_p=getattr(sampling_params, "top_p", 1.0),
            max_tokens=getattr(sampling_params, "max_tokens", 1024),
        )

    @staticmethod
    def _normalize_messages(prompt: Any) -> List[Dict[str, str]]:
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]
        if isinstance(prompt, list):
            return prompt
        raise TypeError(f"Unsupported prompt type for OpenAI backend: {type(prompt)!r}")

    @staticmethod
    def _coerce_text_content(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
            return "".join(parts)
        return str(content)

    @staticmethod
    def _is_timeout_exception(exc: BaseException) -> bool:
        current = exc
        seen = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if isinstance(current, (asyncio.TimeoutError, TimeoutError)):
                return True
            name = current.__class__.__name__.lower()
            if "timeout" in name or "timedout" in name:
                return True
            current = current.__cause__ or current.__context__
        return False

    async def _chat_one(self, prompt: Any, sampling_params: Any) -> RequestOutput:
        messages = self._normalize_messages(prompt)
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            max_tokens=sampling_params.max_tokens,
            n=sampling_params.n,
            timeout=self.request_timeout,
        )

        usage_obj = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage_obj, "total_tokens", prompt_tokens + completion_tokens) or 0)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

        outputs = [
            CompletionOutput(
                index=i,
                text=self._coerce_text_content(choice.message.content),
                token_ids=[0] * completion_tokens,
                cumulative_logprob=None,
                logprobs=None,
                finish_reason=choice.finish_reason,
                usage=usage,
            )
            for i, choice in enumerate(response.choices)
        ]

        return RequestOutput(
            request_id=getattr(response, "id", str(id(prompt))),
            prompt=prompt,
            prompt_token_ids=[0] * prompt_tokens,
            prompt_logprobs=None,
            outputs=outputs,
            finished=True,
            usage=usage,
        )

    async def _chat_one_with_retries(self, prompt: Any, sampling_params: Any) -> Optional[RequestOutput]:
        for attempt in range(1, self.request_retries + 1):
            try:
                return await self._chat_one(prompt, sampling_params)
            except Exception as exc:
                if not self._is_timeout_exception(exc):
                    raise
                if attempt < self.request_retries:
                    await asyncio.sleep(min(2.0, 0.5 * attempt))

        return None

    async def _chat_async(self, prompts: List[Any], sampling_params: Any) -> List[RequestOutput]:
        semaphore = asyncio.Semaphore(self.max_concurrency)
        requested_n = max(1, int(getattr(sampling_params, "n", 1) or 1))
        single_params = self._clone_sampling_params(sampling_params, n=1)

        async def _guarded(prompt: Any, params: Any) -> Optional[RequestOutput]:
            async with semaphore:
                return await self._chat_one_with_retries(prompt, params)

        async def _run_indexed(prompt_idx: int, sample_idx: int, prompt: Any, params: Any):
            response = await _guarded(prompt, params)
            return prompt_idx, sample_idx, response

        total_subrequests = len(prompts) * requested_n
        reporter = _OpenAIProgressReporter(total_subrequests)
        indexed_outputs: List[List[Optional[List[CompletionOutput]]]] = [
            [None] * requested_n for _ in prompts
        ]
        request_ids: List[List[str]] = [[] for _ in prompts]
        failed_subrequests = 0

        params = sampling_params if requested_n == 1 else single_params
        tasks = [
            asyncio.create_task(_run_indexed(prompt_idx, sample_idx, prompt, params))
            for prompt_idx, prompt in enumerate(prompts)
            for sample_idx in range(requested_n)
        ]

        try:
            for task in asyncio.as_completed(tasks):
                prompt_idx, sample_idx, response = await task
                if response is None:
                    failed_subrequests += 1
                    request_ids[prompt_idx].append(f"{prompt_idx}-{sample_idx}-timeout")
                    indexed_outputs[prompt_idx][sample_idx] = []
                else:
                    request_ids[prompt_idx].append(getattr(response, "request_id", f"{prompt_idx}-{sample_idx}"))
                    indexed_outputs[prompt_idx][sample_idx] = response.outputs
                reporter.update()
        finally:
            reporter.close()

        if failed_subrequests:
            print(
                f"[OpenAI] Dropped {failed_subrequests}/{total_subrequests} timed-out completions.",
                flush=True,
            )

        return [
            RequestOutput(
                request_id=",".join(request_ids[prompt_idx]) or f"{id(prompt)}-{requested_n}",
                prompt=prompt,
                prompt_token_ids=[],
                prompt_logprobs=None,
                outputs=[
                    output
                    for output_group in indexed_outputs[prompt_idx]
                    if output_group is not None
                    for output in output_group
                ],
                finished=True,
            )
            for prompt_idx, prompt in enumerate(prompts)
        ]

    def chat(self, prompts, sampling_params, chat_template_kwargs=None):
        del chat_template_kwargs
        return asyncio.run(self._chat_async(prompts, sampling_params))

    def generate(self, prompts, sampling_params):
        return self.chat(prompts, sampling_params)


def create_sampling_params(n: int, temperature: float, max_tokens: int, top_p: Optional[float] = None):
    """Create vLLM SamplingParams when available, otherwise use a lightweight fallback."""
    if top_p is None:
        top_p = 1.0

    try:
        from vllm import SamplingParams as VLLMSamplingParams
    except ImportError:
        return SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens)

    return VLLMSamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens)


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

    backend = get_backend(config)

    if backend == 'openai':
        openai_config = get_openai_config(config)
        return OpenAILLMWrapper(
            api_base=openai_config.get('api_base'),
            api_key=openai_config.get('api_key'),
            model=model_name or openai_config.get('model'),
            verify_ssl=openai_config.get('verify_ssl', False),
            max_concurrency=openai_config.get('max_concurrency', 8),
            request_timeout=openai_config.get('request_timeout', 600),
            request_retries=openai_config.get('request_retries', 3),
        )
    else:
        try:
            from vllm import LLM
        except ImportError as exc:
            raise ImportError(
                "vLLM backend requires the `vllm` package. Install it or switch backend to `openai`."
            ) from exc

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
