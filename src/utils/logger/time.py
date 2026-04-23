"""
Time Logger.

Centralized timing for all phases of self-evolve:
- import: Library import time
- model_load: Model loading time
- vllm_*: vLLM execution time for different phases
- exec: SQL execution time
- sampling: Candidate sampling time (co-evolve)
- critic: Critic scoring time (co-evolve)
- aggregation: Aggregation prompt building time (self-evolve)
"""

import os
import json
import time
from typing import Dict, Any, Optional, List
from datetime import datetime
from contextlib import contextmanager


class TimeLogger:
    """
    Centralized time logging for self-evolve.

    Usage:
        logger = TimeLogger(log_dir='logs/timing', enabled=True)

        # Context manager for automatic timing
        with logger.time('model_load'):
            model = load_model(...)

        # Manual timing
        logger.start('vllm_elicit')
        outputs = llm.generate(...)
        logger.stop('vllm_elicit')

        # At the end
        logger.save_summary()
    """

    def __init__(self, log_dir: str = None, enabled: bool = True):
        self.enabled = enabled
        self.log_dir = log_dir
        self.log_file = None

        # Timing data: phase -> list of durations
        self.timings: Dict[str, List[float]] = {}

        # Active timers: phase -> start_time
        self._active_timers: Dict[str, float] = {}

        # Iteration tracking
        self.current_iteration = 0

        # Metadata
        self.start_time = time.time()
        self.method = None  # 'co-evolve' or 'self-evolve'

        if enabled and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log_file = os.path.join(log_dir, 'timing.jsonl')
            # Write header
            with open(self.log_file, 'w') as f:
                f.write(f"# Timing Log - {datetime.now().isoformat()}\n")

    def set_method(self, method: str):
        """Set the evolution method (co-evolve or self-evolve)."""
        self.method = method

    def set_iteration(self, iteration: int):
        """Set current iteration for logging."""
        self.current_iteration = iteration

    def start(self, phase: str):
        """Start timing a phase."""
        if not self.enabled:
            return
        self._active_timers[phase] = time.time()

    def stop(self, phase: str, extra_info: Dict = None) -> float:
        """
        Stop timing a phase and log it.

        Args:
            phase: Phase name
            extra_info: Additional info to log (e.g., num_prompts, num_candidates)

        Returns:
            Duration in seconds
        """
        if not self.enabled:
            return 0.0

        if phase not in self._active_timers:
            print(f"[TimeLogger] Warning: stop() called for '{phase}' but no timer started")
            return 0.0

        start_time = self._active_timers.pop(phase)
        duration = time.time() - start_time

        # Store duration
        if phase not in self.timings:
            self.timings[phase] = []
        self.timings[phase].append(duration)

        # Log to file
        self._log_entry(phase, duration, extra_info)

        return duration

    @contextmanager
    def time(self, phase: str, extra_info: Dict = None):
        """
        Context manager for timing.

        Usage:
            with logger.time('model_load'):
                model = load_model()
        """
        self.start(phase)
        try:
            yield
        finally:
            self.stop(phase, extra_info)

    def log_instant(self, phase: str, duration: float, extra_info: Dict = None):
        """Log a pre-computed duration (e.g., from external timing)."""
        if not self.enabled:
            return

        if phase not in self.timings:
            self.timings[phase] = []
        self.timings[phase].append(duration)

        self._log_entry(phase, duration, extra_info)

    def _log_entry(self, phase: str, duration: float, extra_info: Dict = None):
        """Write a log entry to file."""
        if not self.log_file:
            return

        entry = {
            'timestamp': datetime.now().isoformat(),
            'phase': phase,
            'duration_sec': round(duration, 4),
            'iteration': self.current_iteration,
            'method': self.method,
        }
        if extra_info:
            entry.update(extra_info)

        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def get_total(self, phase: str) -> float:
        """Get total time for a phase."""
        return sum(self.timings.get(phase, []))

    def get_average(self, phase: str) -> float:
        """Get average time for a phase."""
        times = self.timings.get(phase, [])
        return sum(times) / len(times) if times else 0.0

    def get_count(self, phase: str) -> int:
        """Get number of timing entries for a phase."""
        return len(self.timings.get(phase, []))

    def get_summary(self) -> Dict[str, Dict[str, Any]]:
        """Get timing summary for all phases."""
        summary = {}
        for phase, times in self.timings.items():
            summary[phase] = {
                'count': len(times),
                'total_sec': round(sum(times), 4),
                'avg_sec': round(sum(times) / len(times), 4) if times else 0,
                'min_sec': round(min(times), 4) if times else 0,
                'max_sec': round(max(times), 4) if times else 0,
            }

        # Add overall time
        summary['_overall'] = {
            'total_sec': round(time.time() - self.start_time, 4),
            'method': self.method,
        }

        return summary

    def print_summary(self):
        """Print timing summary to console."""
        if not self.enabled:
            return

        summary = self.get_summary()
        overall = summary.pop('_overall', {})

        print(f"\n{'='*60}")
        print(f"Timing Summary ({self.method or 'unknown'} method)")
        print(f"{'='*60}")

        # Group phases by category
        categories = {
            'Setup': ['import', 'model_load', 'dataset_load'],
            'vLLM': [k for k in summary if k.startswith('vllm_')],
            'Execution': ['exec', 'exec_batch'],
            'Lineage-specific': ['critic', 'sampling', 'score_and_target', 'grouping'],
            'Iteration-specific': ['aggregation', 'select_candidates'],
            'Other': [],
        }

        # Find uncategorized
        all_categorized = set()
        for phases in categories.values():
            all_categorized.update(phases)
        categories['Other'] = [k for k in summary if k not in all_categorized]

        for category, phases in categories.items():
            relevant = [(p, summary[p]) for p in phases if p in summary]
            if not relevant:
                continue

            print(f"\n{category}:")
            for phase, stats in relevant:
                print(f"  {phase:25} total={stats['total_sec']:8.2f}s  "
                      f"avg={stats['avg_sec']:6.3f}s  count={stats['count']}")

        print(f"\n{'─'*60}")
        print(f"Total elapsed time: {overall.get('total_sec', 0):.2f}s")
        print(f"{'='*60}\n")

    def save_summary(self):
        """Save summary to JSON file."""
        if not self.enabled or not self.log_dir:
            return

        summary = self.get_summary()
        summary_file = os.path.join(self.log_dir, 'timing_summary.json')

        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"[TimeLogger] Summary saved to: {summary_file}")


# Global singleton for import timing
_global_time_logger: Optional[TimeLogger] = None
_import_start_time: float = 0.0


def get_global_time_logger() -> Optional[TimeLogger]:
    """Get the global time logger instance."""
    global _global_time_logger
    return _global_time_logger


def set_global_time_logger(logger: TimeLogger):
    """Set the global time logger instance."""
    global _global_time_logger
    _global_time_logger = logger


def start_import_timer():
    """Start timing library imports (call at very beginning of script)."""
    global _import_start_time
    _import_start_time = time.time()


def stop_import_timer(logger: TimeLogger = None):
    """Stop import timing and log it."""
    global _import_start_time
    if _import_start_time <= 0:
        return 0.0

    duration = time.time() - _import_start_time
    _import_start_time = 0.0

    target_logger = logger or get_global_time_logger()
    if target_logger:
        target_logger.log_instant('import', duration)

    return duration
