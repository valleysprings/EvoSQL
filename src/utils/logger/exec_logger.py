"""
SQL Execution Logger.

Logs SQL execution results including:
- SQL query
- Execution status (success, error, timeout)
- Result info (row count, columns)
- Error messages
"""

import os
import json
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime


class ExecLogger:
    """Logger for SQL execution results."""

    def __init__(self, log_dir: str, enabled: bool = False, model_tag: str = "model"):
        self.enabled = enabled
        self.log_dir = log_dir
        self.log_file = None
        self.call_count = 0
        self.total_executions = 0
        self.success_count = 0
        self.error_count = 0
        self.timeout_count = 0
        self.empty_count = 0

        if enabled and log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log_file = os.path.join(log_dir, f'{model_tag}.jsonl')
            # Write header
            with open(self.log_file, 'w') as f:
                f.write(f"# SQL Execution Log - {datetime.now().isoformat()}\n")

    def log_execution(
        self,
        problem_idx: int,
        sql: str,
        exec_info: Dict,
        db_path: str = "",
        db_id: str = "",
        iteration: int = 0,
        source: str = "unknown",
    ):
        """
        Log a single SQL execution result.

        Args:
            problem_idx: Index of the problem
            sql: SQL query
            exec_info: Execution info dict
            db_path: Path to database
            db_id: Database ID
            iteration: Current iteration
            source: Source of the SQL (elicit, mutation, overgen)
        """
        if not self.enabled or not self.log_file:
            return

        self.total_executions += 1

        # Track statistics
        if exec_info.get('timeout', False):
            self.timeout_count += 1
            status = 'timeout'
        elif not exec_info.get('syntax_valid', True):
            self.error_count += 1
            status = 'syntax_error'
        elif exec_info.get('execution_error'):
            self.error_count += 1
            status = 'runtime_error'
        elif not exec_info.get('has_result', True):
            self.empty_count += 1
            status = 'empty_result'
        else:
            self.success_count += 1
            status = 'success'

        entry = {
            'execution_id': self.total_executions,
            'problem_idx': problem_idx,
            'iteration': iteration,
            'source': source,
            'timestamp': datetime.now().isoformat(),
            'db_id': db_id,
            'db_path': db_path,
            'sql': sql,
            'status': status,
            'syntax_valid': exec_info.get('syntax_valid', False),
            'has_result': exec_info.get('has_result', False),
            'timeout': exec_info.get('timeout', False),
            'row_count': exec_info.get('row_count', 0),
            'execution_time': exec_info.get('execution_time', 0),
            'error_message': str(exec_info.get('error_message', '')) if exec_info.get('error_message') else '',
            'result_hash': exec_info.get('result_hash', ''),
        }
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def log_batch(
        self,
        executions: List[Tuple[int, str, Dict]],
        db_id: str = "",
        iteration: int = 0,
        source: str = "batch",
    ):
        """
        Log a batch of SQL execution results.

        Args:
            executions: List of (problem_idx, sql, exec_info) tuples
            db_id: Database ID
            iteration: Current iteration
            source: Source of the batch
        """
        if not self.enabled or not self.log_file:
            return

        self.call_count += 1

        for problem_idx, sql, exec_info in executions:
            self.log_execution(
                problem_idx=problem_idx,
                sql=sql,
                exec_info=exec_info,
                db_id=db_id,
                iteration=iteration,
                source=source,
            )

    def log_summary(self):
        """Log summary statistics."""
        if self.enabled and self.log_file:
            print(f"[Debug] SQL executions logged to: {self.log_file}")
            print(f"        Total: {self.total_executions}, Success: {self.success_count}, "
                  f"Error: {self.error_count}, Timeout: {self.timeout_count}, Empty: {self.empty_count}")

    def get_stats(self) -> Dict[str, Any]:
        """Get logging statistics."""
        return {
            'call_count': self.call_count,
            'total_executions': self.total_executions,
            'success_count': self.success_count,
            'error_count': self.error_count,
            'timeout_count': self.timeout_count,
            'empty_count': self.empty_count,
            'log_file': self.log_file,
        }

    def get_success_rate(self) -> float:
        """Get execution success rate."""
        if self.total_executions == 0:
            return 0.0
        return self.success_count / self.total_executions
