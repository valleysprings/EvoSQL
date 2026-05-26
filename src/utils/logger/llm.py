"""
LLM I/O Logger.

Logs LLM input/output for each phase (elicit, mutation, critic) as JSONL.
Output goes to the same logs/ directory as candidates_debug.log.
"""

import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime


class LLMLogger:
    """Logger for LLM input/output across all phases."""

    def __init__(
        self,
        log_dir: str,
        model_tag: str = "model",
        enabled: bool = True,
        tokenizer = None,
    ):
        self.enabled = enabled
        self.log_dir = log_dir
        self.model_tag = model_tag
        self.tokenizer = tokenizer
        self.log_file = None
        self.call_count = 0
        self.suffix = ""

        if enabled and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            # Don't create file here; reset() or first log() will create it.
            # This avoids 0-byte ghost files when reset(suffix) is called later.
            self.log_file = os.path.join(log_dir, f'{model_tag}_llm.jsonl')

    @staticmethod
    def _extract_message_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(item.get("text", ""))
                    elif "content" in item:
                        parts.append(str(item.get("content", "")))
            return "".join(parts)
        return str(content)

    def _estimate_tokens(self, text: str) -> Optional[int]:
        if self.tokenizer is None:
            return None
        try:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                return None
        except Exception:
            return None

    def _summarize_messages(self, prompt: Any) -> Dict[str, Any]:
        if not isinstance(prompt, list):
            text = prompt if isinstance(prompt, str) else str(prompt)
            token_count = self._estimate_tokens(text)
            return {
                "input_format": "text",
                "input_message_count": 1,
                "input_token_count_estimated": token_count,
                "input_role_stats": {
                    "user": {
                        "message_count": 1,
                        "token_count_estimated": token_count,
                    }
                },
            }

        role_stats: Dict[str, Dict[str, Any]] = {}
        total_tokens = 0
        has_token_estimate = False

        for message in prompt:
            role = message.get("role", "unknown")
            text = self._extract_message_text(message.get("content"))
            token_count = self._estimate_tokens(text)

            stats = role_stats.setdefault(
                role,
                {
                    "message_count": 0,
                    "token_count_estimated": 0,
                },
            )
            stats["message_count"] += 1
            if token_count is not None:
                stats["token_count_estimated"] += token_count
                total_tokens += token_count
                has_token_estimate = True

        return {
            "input_format": "messages",
            "input_message_count": len(prompt),
            "input_token_count_estimated": total_tokens if has_token_estimate else None,
            "input_role_stats": role_stats,
        }

    def _response_token_count(self, response_obj: Any, response_text: str) -> Optional[int]:
        token_ids = getattr(response_obj, "token_ids", None)
        if token_ids:
            return len(token_ids)

        usage = getattr(response_obj, "usage", None)
        if isinstance(usage, dict):
            completion_tokens = usage.get("completion_tokens")
            if completion_tokens is not None:
                return int(completion_tokens)

        return self._estimate_tokens(response_text)

    def reset(self, suffix: str = ""):
        """Reset for a new run."""
        self.call_count = 0
        self.suffix = suffix
        if self.enabled and self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)

    def log(
        self,
        phase: str,
        iteration: int,
        prompts: List[str],
        responses: Optional[List[List[str]]] = None,
        outputs: Optional[List[Any]] = None,
        problem_indices: List[int] = None,
        sampling_params: Dict[str, Any] = None,
        extra: Dict[str, Any] = None,
    ):
        """
        Log a batch of LLM calls.

        Args:
            phase: 'elicit', 'mutation', or 'critic'
            iteration: Current iteration
            prompts: List of input prompts
            responses: List of response lists (one list per prompt)
            problem_indices: Optional per-prompt problem index
            sampling_params: Sampling parameters used
            extra: Optional extra metadata
        """
        if not self.enabled or not self.log_dir:
            return

        self.call_count += 1
        ts = datetime.now().isoformat()

        # Generate file name based on phase and iteration
        log_file = os.path.join(self.log_dir, f'{self.model_tag}{self.suffix}_round{iteration}_{phase}.jsonl')

        with open(log_file, 'a') as f:
            for i, prompt in enumerate(prompts):
                output = outputs[i] if outputs else None
                resp_list = responses[i] if responses is not None else []
                if not resp_list and output is not None:
                    resp_list = [o.text for o in getattr(output, 'outputs', [])]

                prompt_stats = self._summarize_messages(prompt)
                prompt_token_ids = getattr(output, 'prompt_token_ids', None) if output is not None else None
                input_token_count = len(prompt_token_ids) if prompt_token_ids else prompt_stats.get('input_token_count_estimated')

                output_details = []
                output_token_count = 0
                has_output_tokens = False

                if output is not None and getattr(output, 'outputs', None) is not None:
                    for response_idx, response_obj in enumerate(output.outputs):
                        response_text = getattr(response_obj, 'text', '')
                        token_count = self._response_token_count(response_obj, response_text)
                        output_details.append({
                            'response_idx': response_idx,
                            'completion_token_count': token_count,
                            'token_count': token_count,
                            'finish_reason': getattr(response_obj, 'finish_reason', None),
                        })
                        if token_count is not None:
                            output_token_count += token_count
                            has_output_tokens = True
                else:
                    for response_idx, response_text in enumerate(resp_list):
                        token_count = self._estimate_tokens(response_text)
                        output_details.append({
                            'response_idx': response_idx,
                            'completion_token_count': token_count,
                            'token_count': token_count,
                            'finish_reason': None,
                        })
                        if token_count is not None:
                            output_token_count += token_count
                            has_output_tokens = True

                output_token_value = output_token_count if has_output_tokens else None
                entry = {
                    'call_id': self.call_count,
                    'role': phase,
                    'phase': phase,
                    'iteration': iteration,
                    'prompt_idx': i,
                    'problem_idx': problem_indices[i] if problem_indices else None,
                    'timestamp': ts,
                    'input': prompt,
                    'output': resp_list,
                    'input_format': prompt_stats['input_format'],
                    'input_message_count': prompt_stats['input_message_count'],
                    'input_role_stats': prompt_stats['input_role_stats'],
                    'infill_token_count': input_token_count,
                    'prompt_token_count': input_token_count,
                    'input_token_count': input_token_count,
                    'output_count': len(resp_list),
                    'output_token_count': output_token_value,
                    'completion_token_count': output_token_value,
                    'total_token_count': (
                        (input_token_count or 0) + (output_token_value or 0)
                        if input_token_count is not None or output_token_value is not None
                        else None
                    ),
                    'output_details': output_details,
                }
                if sampling_params:
                    entry['sampling_params'] = sampling_params
                if extra:
                    entry.update(extra)
                for optional_key in (
                    'stage',
                    'M',
                    'K',
                    'metric_K',
                    'group_critic',
                    'retry',
                    'status',
                ):
                    entry.setdefault(optional_key, None)
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def log_summary(self):
        """Print summary."""
        if self.enabled and self.log_file:
            print(f"[LLM Log] {self.call_count} calls logged to: {self.log_file}")
