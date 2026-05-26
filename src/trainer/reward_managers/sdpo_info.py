"""Zero-reward info manager for two-stage SDPO training."""

from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, Callable, Optional

import psutil
import torch
from transformers import PreTrainedTokenizer

from verl import DataProto
from verl.utils.ray_utils import get_event_loop
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager.abstract import AbstractRewardManager


async def _single_compute_score(
    evaluation_func: Callable,
    completion: str,
    reference: Any,
    task: Any,
    task_extra_info: Any,
    executor: ProcessPoolExecutor,
    timeout: float = 300.0,
):
    loop = get_event_loop()
    try:
        future = loop.run_in_executor(executor, partial(evaluation_func, task, completion, reference, task_extra_info))
        return await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError:
        return {
            "score": 0.0,
            "acc": 0.0,
            "feedback": "Evaluation timed out.",
            "pred_sql": "",
            "format_correct": False,
            "world_model_exec_block": "Evaluation timed out.",
            "world_model_exec_status": "TIMEOUT",
            "timeout": True,
        }
    except Exception as exc:  # pragma: no cover - defensive against worker crashes
        message = f"Evaluation failed: {exc}"
        return {
            "score": 0.0,
            "acc": 0.0,
            "feedback": message,
            "pred_sql": "",
            "format_correct": False,
            "world_model_exec_block": message,
            "world_model_exec_status": "ERROR",
            "error": str(exc),
            "timeout": False,
        }


async def _parallel_compute_score_async(
    evaluation_func: Callable,
    completions: list[str],
    references: list[Any],
    tasks: list[Any],
    extra_info: Optional[list[Any]] = None,
    num_processes: int = 64,
) -> list[Any]:
    if extra_info is None:
        extra_info = [None] * len(tasks)

    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        try:
            jobs = [
                _single_compute_score(evaluation_func, c, r, t, ei, executor, timeout=300.0)
                for c, r, t, ei in zip(completions, references, tasks, extra_info, strict=True)
            ]
            return await asyncio.gather(*jobs, return_exceptions=False)
        finally:
            for pid in list(executor._processes.keys()):
                try:
                    proc = psutil.Process(pid)
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except psutil.TimeoutExpired:
                        proc.kill()
                except Exception:
                    pass


def _run_reward_scoring(
    evaluation_func: Callable,
    completions: list[str],
    references: list[Any],
    tasks: list[Any],
    extra_info: Optional[list[Any]] = None,
    num_processes: int = 64,
) -> list[Any]:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(
            _parallel_compute_score_async(
                evaluation_func,
                completions=completions,
                references=references,
                tasks=tasks,
                extra_info=extra_info,
                num_processes=num_processes,
            )
        )
    finally:
        loop.close()


class SDPOInfoRewardManager(AbstractRewardManager):
    """Preserve rollout-side structured info while keeping scalar reward neutral."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        num_examine: int,
        compute_score: Optional[Callable] = None,
        reward_fn_key: str = "data_source",
        num_processes: int = 64,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.num_processes = num_processes

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

        prompt_ids = data.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]
        response_ids = data.batch["responses"]
        valid_response_lengths = data.batch["attention_mask"][:, prompt_length:].sum(dim=-1)
        decoded_responses = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        references = [item.non_tensor_batch["reward_model"]["ground_truth"] for item in data]
        data_sources = list(data.non_tensor_batch[self.reward_fn_key])

        extra_infos: list[dict[str, Any]] = []
        is_validate = bool(data.meta_info.get("validate", False))
        validation_label = str(data.meta_info.get("validation_label", "") or "")
        for item in data:
            response = item.batch["responses"]
            extra_info = dict(item.non_tensor_batch.get("extra_info", {}) or {})
            extra_info["validate"] = is_validate
            extra_info["validation_label"] = validation_label
            extra_info["num_turns"] = item.non_tensor_batch.get("__num_turns__", None)
            extra_info["rollout_reward_scores"] = item.non_tensor_batch.get("reward_scores", {})
            extra_info["truncated"] = not (response == self.tokenizer.eos_token_id).any().item()
            extra_infos.append(extra_info)

        results = _run_reward_scoring(
            self.compute_score,
            completions=decoded_responses,
            references=references,
            tasks=data_sources,
            extra_info=extra_infos,
            num_processes=self.num_processes,
        )
        reward_extra_info = {
            key: [None] * len(results)
            for key in {key for result in results if isinstance(result, dict) for key in result.keys()}
        }

        already_printed: dict[Any, int] = {}
        for idx, result in enumerate(results):
            if isinstance(result, dict):
                reward = float(result.get("score", 0.0))
                for key, value in result.items():
                    reward_extra_info[key][idx] = value
            elif isinstance(result, (int, float, bool)):
                reward = float(result)
            else:
                reward = 0.0

            reward_tensor[idx, valid_response_lengths[idx].item() - 1] = reward

            data_source = data_sources[idx]
            count = already_printed.get(data_source, 0)
            if count < self.num_examine:
                already_printed[data_source] = count + 1
                print(decoded_responses[idx])

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        return reward_tensor
