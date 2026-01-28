"""
vLLM Debug Logger.

Logs vLLM prompts and responses for debugging and analysis.
"""

import os
import json
from typing import List
from datetime import datetime


class VLLMDebugLogger:
    """Logger for vLLM prompts and responses."""

    def __init__(self, log_dir: str, enabled: bool = False, model_tag: str = "model"):
        self.enabled = enabled
        self.log_dir = log_dir
        self.log_file = None
        self.call_count = 0

        if enabled and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log_file = os.path.join(log_dir, f'{model_tag}.jsonl')
            # Write header
            with open(self.log_file, 'w') as f:
                f.write(f"# vLLM Debug Log - {datetime.now().isoformat()}\n")

    def log_call(self, phase: str, prompts: List[str], responses: List[List[str]],
                 sampling_params: dict, iteration: int = 0):
        """Log a vLLM call with prompts and responses."""
        if not self.enabled or not self.log_file:
            return

        self.call_count += 1

        for i, (prompt, resp_list) in enumerate(zip(prompts, responses)):
            entry = {
                'call_id': self.call_count,
                'prompt_idx': i,
                'phase': phase,
                'iteration': iteration,
                'timestamp': datetime.now().isoformat(),
                'sampling_params': sampling_params,
                'prompt': prompt,
                'responses': resp_list,
            }
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def log_summary(self):
        """Log summary statistics."""
        if self.enabled and self.log_file:
            print(f"[Debug] vLLM calls logged to: {self.log_file} ({self.call_count} calls)")
