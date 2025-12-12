"""
DSPy Modules aligned with src/prompt/ structure.

These modules directly correspond to the prompt templates in src/prompt/:
- v3_skeleton.py -> V3MutationModule, V3ScoreAndTargetModule
- v2_execution.py -> V2ElicitModule, V2AggregationModule
- v1_rsa.py -> V1RSAModule
"""

from .v3_modules import V3MutationModule, V3ScoreAndTargetModule
from .v2_modules import V2ElicitModule, V2AggregationModule
from .v1_modules import V1RSAModule

__all__ = [
    'V3MutationModule',
    'V3ScoreAndTargetModule',
    'V2ElicitModule',
    'V2AggregationModule',
    'V1RSAModule',
]
