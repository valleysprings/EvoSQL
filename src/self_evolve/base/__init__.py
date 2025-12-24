"""
Base utilities and abstract base class for Self-Evolve.

Core:
- BaseSelfEvolve: Abstract base class for all self-evolve variants

Shared utilities (used by V1, V2, V3):
- SQL extraction and execution (from utils/)
- Checkpoint save/load
- Candidate evaluation
- Context window management

V3-specific:
- CandidatePool: Advanced pool with confidence scoring, verifier integration
  (V1/V2 use simple list storage in problem['candidates'])
"""

import os
import sys
# Add src directory to path for utils imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

# Re-export from utils module
from utils.parser.llm import (
    extract_sql_from_response,
    get_exec_status_string,
)
from utils.eval.sql_execution import (
    execute_sql_check,
    execute_candidates_parallel,
    execute_candidates_batch,
    DEFAULT_NUM_WORKERS,
    DEFAULT_TIMEOUT,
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

from .candidate_pool import CandidatePool
from .base_evolve import BaseSelfEvolve

__all__ = [
    # Core base class
    'BaseSelfEvolve',
    # SQL utils
    'extract_sql_from_response',
    'execute_sql_check',
    'execute_candidates_parallel',
    'execute_candidates_batch',
    'get_exec_status_string',
    'DEFAULT_NUM_WORKERS',
    'DEFAULT_TIMEOUT',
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
    # Candidate pool
    'CandidatePool',
]
