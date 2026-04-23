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
    ):
        self.enabled = enabled
        self.log_dir = log_dir
        self.model_tag = model_tag
        self.log_file = None
        self.call_count = 0
        self.suffix = ""

        if enabled and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            # Don't create file here; reset() or first log() will create it.
            # This avoids 0-byte ghost files when reset(suffix) is called later.
            self.log_file = os.path.join(log_dir, f'{model_tag}_llm.jsonl')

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
        responses: List[List[str]],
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
            for i, (prompt, resp_list) in enumerate(zip(prompts, responses)):
                entry = {
                    'call_id': self.call_count,
                    'phase': phase,
                    'iteration': iteration,
                    'prompt_idx': i,
                    'problem_idx': problem_indices[i] if problem_indices else None,
                    'timestamp': ts,
                    'input': prompt,
                    'output': resp_list,
                }
                if sampling_params:
                    entry['sampling_params'] = sampling_params
                if extra:
                    entry.update(extra)
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def log_summary(self):
        """Print summary."""
        if self.enabled and self.log_file:
            print(f"[LLM Log] {self.call_count} calls logged to: {self.log_file}")
