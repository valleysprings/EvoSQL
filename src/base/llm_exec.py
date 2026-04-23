"""Unified prompt selection and vLLM execution.

Single source of truth for:
- System prompt selection by phase
- Prompt rendering with chat templates
- vLLM execution with appropriate configs
"""

from typing import List, Any, Optional, Dict
from vllm import SamplingParams


def _get_system_prompt(phase: str) -> str:
    """Select system prompt by phase."""
    from prompt.system import (
        SQL_EXPERT_SYSTEM_ELICIT,
        SQL_EXPERT_SYSTEM_AGGREGATE,
        SQL_EXPERT_SYSTEM_CRITIC,
    )

    if phase == "elicit":
        return SQL_EXPERT_SYSTEM_ELICIT
    elif phase in ("aggregate", "mutation"):
        return SQL_EXPERT_SYSTEM_AGGREGATE
    elif phase == "critic":
        return SQL_EXPERT_SYSTEM_CRITIC
    else:
        raise ValueError(f"Unknown phase: {phase}") 


def render_prompt(user_prompt: str, phase: str = "aggregate"):
    """Render user prompt with system prompt as messages for chat API."""
    system_prompt = _get_system_prompt(phase)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    return messages


def execute_with_critic_config(
    llm,
    prompts: List[str],
    temperature: float,
    max_tokens: int,
    time_logger=None,
    phase: str = 'vllm_scoring',
    llm_logger=None,
    iteration: int = 0,
    problem_indices: List[int] = None
) -> List[Any]:
    """Execute with critic config (applies enable_thinking override)."""
    from config import get_config, _enable_thinking_override
    config = get_config()
    critic_config = config.get('critic', {})
    chat_template_kwargs = critic_config.get('chat_template_kwargs', {}).copy()

    if _enable_thinking_override is not None:
        chat_template_kwargs['enable_thinking'] = _enable_thinking_override

    sampling_params = SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens)

    if time_logger:
        time_logger.start(phase)
    outputs = llm.chat(prompts, sampling_params, chat_template_kwargs=chat_template_kwargs)
    if time_logger:
        time_logger.stop(phase, {'num_prompts': len(prompts)})

    if llm_logger:
        responses = [[o.text for o in out.outputs] for out in outputs]
        llm_logger.log(
            phase="critic", iteration=iteration, prompts=prompts, responses=responses,
            problem_indices=problem_indices,
            sampling_params={'n': 1, 'temperature': temperature, 'max_tokens': max_tokens}
        )

    return outputs


def execute_with_generation_config(
    llm,
    prompts: List[str],
    n: int,
    temperature: float,
    max_tokens: int,
    time_logger=None,
    phase: str = 'vllm_generate',
    extra_metadata: Optional[Dict] = None,
    llm_logger=None,
    llm_phase: str = None,
    iteration: int = 0,
    problem_indices: List[int] = None
) -> List[Any]:
    """Execute with generation config."""
    from config import get_generation_config
    gen_config = get_generation_config()
    chat_template_kwargs = gen_config.get('chat_template_kwargs', {})

    sampling_params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens)

    if time_logger:
        time_logger.start(phase)
    outputs = llm.chat(prompts, sampling_params, chat_template_kwargs=chat_template_kwargs)
    if time_logger:
        metadata = {'num_prompts': len(prompts), 'n': n}
        if extra_metadata:
            metadata.update(extra_metadata)
        time_logger.stop(phase, metadata)

    if llm_logger and llm_phase:
        responses = [[o.text for o in out.outputs] for out in outputs]
        llm_logger.log(
            phase=llm_phase, iteration=iteration, prompts=prompts, responses=responses,
            problem_indices=problem_indices,
            sampling_params={'n': n, 'temperature': temperature, 'max_tokens': max_tokens}
        )

    return outputs
