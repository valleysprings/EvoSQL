"""
Base utilities for Self-Evolve.

This module provides shared functionality:
- sql_utils: SQL extraction and execution
- prompt_utils: Prompt building and chat templates
- checkpoint: Checkpoint save/load
- evaluation: Candidate evaluation
"""

from .sql_utils import (
    extract_sql_from_response,
    execute_sql_check,
    execute_candidates_parallel,
    get_exec_status_string,
)

from .prompt_utils import (
    make_chat_message,
    make_chat_prompt,
    render_chat_template,
)

from .checkpoint import (
    load_latest_checkpoint,
    save_checkpoint,
)

from .evaluation import (
    evaluate_candidates,
    evaluate_iteration,
)

from .context import (
    manage_context_window,
    flatten_candidates,
    uniform_sample,
)

__all__ = [
    # SQL utils
    'extract_sql_from_response',
    'execute_sql_check',
    'execute_candidates_parallel',
    'get_exec_status_string',
    # Prompt utils
    'make_chat_message',
    'make_chat_prompt',
    'render_chat_template',
    # Checkpoint
    'load_latest_checkpoint',
    'save_checkpoint',
    # Evaluation
    'evaluate_candidates',
    'evaluate_iteration',
    # Context
    'manage_context_window',
    'flatten_candidates',
    'uniform_sample',
]
