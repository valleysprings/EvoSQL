"""
Progress Logger.

Unified logging for self-evolve progress messages.
Replaces scattered print() statements with controlled logging.

Modes:
- verbose=True: Print all progress messages to console
- verbose=False: Silent mode (no console output)
- debug=True: Also write to debug log file
"""

import os
import sys
from typing import Optional
from datetime import datetime


class ProgressLogger:
    """
    Unified progress logger for self-evolve.

    Usage:
        logger = ProgressLogger(verbose=True, debug=False)
        logger.info("Starting iteration 0...")
        logger.debug("Detailed debug info")  # Only when debug=True
        logger.section("Round 0: Elicit")  # Section headers
    """

    def __init__(
        self,
        verbose: bool = True,
        debug: bool = False,
        log_dir: str = None,
        log_file: str = "progress.log",
    ):
        """
        Initialize progress logger.

        Args:
            verbose: Print to console (default True)
            debug: Enable debug messages and file logging
            log_dir: Directory for log file (only used when debug=True)
            log_file: Log filename
        """
        self.verbose = verbose
        self.debug_enabled = debug  # Renamed to avoid shadowing debug() method
        self.log_dir = log_dir
        self._file = None

        if debug and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, log_file)
            self._file = open(log_path, 'w')
            self._file.write(f"# Progress Log - {datetime.now().isoformat()}\n\n")

    def _write(self, msg: str, level: str = "INFO", force: bool = False):
        """Internal write method."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {msg}"

        # Console output (with timestamp)
        if self.verbose or force:
            print(formatted)

        # File output (debug mode)
        if self._file:
            self._file.write(f"[{level}] {formatted}\n")
            self._file.flush()

    def info(self, msg: str):
        """Log info message (shown when verbose=True)."""
        self._write(msg, "INFO")

    def debug(self, msg: str):
        """Log debug message (only shown/written when debug=True)."""
        if self.debug_enabled:
            self._write(f"[DEBUG] {msg}", "DEBUG")

    def warning(self, msg: str):
        """Log warning message (always shown)."""
        self._write(f"[Warning] {msg}", "WARN", force=True)

    def error(self, msg: str):
        """Log error message (always shown)."""
        self._write(f"[Error] {msg}", "ERROR", force=True)

    def section(self, title: str, char: str = "=", width: int = 60):
        """Log section header."""
        line = char * width
        self._write(f"\n{line}")
        self._write(title)
        self._write(line)

    def subsection(self, title: str, char: str = "-", width: int = 40):
        """Log subsection header."""
        line = char * width
        self._write(f"\n{line}")
        self._write(title)

    def step(self, msg: str):
        """Log a step in the process (e.g., [vLLM #1], [CPU])."""
        self._write(msg, "STEP")

    def detail(self, msg: str):
        """Log detail info (indented)."""
        self._write(f"         {msg}", "DETAIL")

    def summary(self, msg: str):
        """Log summary info."""
        self._write(f"\n{'─'*40}")
        self._write(msg)

    def close(self):
        """Close log file."""
        if self._file:
            self._file.close()
            self._file = None

    def __del__(self):
        self.close()


# Global logger instance
_global_progress_logger: Optional[ProgressLogger] = None


def get_progress_logger() -> ProgressLogger:
    """Get global progress logger (creates default if not set)."""
    global _global_progress_logger
    if _global_progress_logger is None:
        _global_progress_logger = ProgressLogger(verbose=True, debug=False)
    return _global_progress_logger


def set_progress_logger(logger: ProgressLogger):
    """Set global progress logger."""
    global _global_progress_logger
    _global_progress_logger = logger
