"""
Compatibility module for loading old checkpoints.

This module provides stub functions/constants that were previously in utils.skeleton_utils.
It's needed for pickle to deserialize old checkpoint files.
"""

def extract_skeleton(*args, **kwargs):
    return ""

def extract_skeleton_simple(*args, **kwargs):
    return ""

def check_consistency(*args, **kwargs):
    return True

def run_verifier_batch(*args, **kwargs):
    return []

def load_llm_config(*args, **kwargs):
    return {}

# Default constants
DEFAULT_SKELETON_TEMPERATURE = 0.0
DEFAULT_SKELETON_MAX_TOKENS = 256
DEFAULT_VERIFIER_TEMPERATURE = 0.3
DEFAULT_VERIFIER_MAX_TOKENS = 512
DEFAULT_EXEC_TIMEOUT = 30.0
DEFAULT_VALID_RATIO_THRESHOLD = 0.5
DEFAULT_CONSISTENCY_THRESHOLD = 0.8
