"""
DSPy Prompt Optimization Modules for SQL-R2

This is an independent component for DSPy-based prompt optimization.
Uses training data from SQL-R1 to learn optimal prompt structures for V1-V3 variants.

Directory Structure:
    src/dspy_modules/
    ├── __init__.py          # This file
    ├── config.py            # DSPy configuration
    ├── data_loader.py       # Training data loading
    ├── metrics.py           # Evaluation metrics
    ├── v1/                  # V1 RSA modules
    │   └── rsa_aggregator.py
    ├── v2/                  # V2 Execution-based modules
    │   ├── elicitor.py
    │   └── aggregator.py
    ├── v3/                  # V3 Skeleton-based modules
    │   ├── scorer.py
    │   ├── target_selector.py
    │   ├── mutators/        # Fine-grained mutation modules
    │   │   ├── select_mutator.py
    │   │   ├── where_mutator.py
    │   │   ├── join_mutator.py
    │   │   └── ...
    │   └── orchestrator.py
    └── optimize.py          # Main optimization script

Usage:
    from src.dspy_modules import configure_dspy, load_training_data
    from src.dspy_modules.v3 import SkeletonScorer, TargetSelector

    # Configure DSPy
    configure_dspy()

    # Load data
    examples = load_training_data('data/train.parquet')

    # Use modules
    scorer = SkeletonScorer()
    result = scorer(schema=..., question=..., sql=...)
"""

from .config import configure_dspy, configure_vllm, get_default_config, DSPyConfig
from .data_loader import (
    load_training_data,
    split_train_dev,
    load_by_complexity,
    create_mutation_examples
)
from .metrics import (
    ExecutionAccuracy,
    syntax_accuracy,
    execution_accuracy,
    check_syntax,
    normalize_sql
)

__all__ = [
    # Config
    'configure_dspy',
    'configure_vllm',
    'get_default_config',
    'DSPyConfig',
    # Data
    'load_training_data',
    'split_train_dev',
    'load_by_complexity',
    'create_mutation_examples',
    # Metrics
    'ExecutionAccuracy',
    'syntax_accuracy',
    'execution_accuracy',
    'check_syntax',
    'normalize_sql',
]
