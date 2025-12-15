"""
Compatibility module for loading old checkpoints.

This module provides stub functions that were previously in utils.sql_utils.
It's needed for pickle to deserialize old checkpoint files.
"""

def extract_sql_from_response(*args, **kwargs):
    pass

def execute_sql_check(*args, **kwargs):
    pass

def execute_candidates_parallel(*args, **kwargs):
    pass

def get_exec_status_string(*args, **kwargs):
    return ""
