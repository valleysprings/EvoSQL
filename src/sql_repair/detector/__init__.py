"""
SQL Critic / Detector Module

Structure:
├── data_gen/      # 对应 sh/multi_turn/critic-data/
│   ├── error_types.py         - Error type definitions
│   ├── clause_detector.py     - Rule-based clause error detection
│   └── filter_critic_data.py  - Filter high-conf-wrong samples
│
└── training/      # 对应 sh/multi_turn/critic-train/
    ├── format_training_data.py - Convert to LlamaFactory format
    ├── train_star.py           - STaR training loop
    └── merge_lora.py           - Merge LoRA adapters
"""

# Re-export from data_gen for backwards compatibility
from .data_gen.error_types import ClauseType, ErrorType, ClauseError, DetectionResult, classify_error_severity
from .data_gen.clause_detector import ClauseErrorDetector

__all__ = [
    'ClauseType',
    'ErrorType',
    'ClauseError',
    'DetectionResult',
    'classify_error_severity',
    'ClauseErrorDetector',
]
