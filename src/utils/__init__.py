"""
Utils module for TTS².

Structure:
- parser/: LLM output parsing
  - llm: Extract SQL from LLM responses
  - args: CLI argument parser
- eval/: Evaluation and testing
  - sql_execution: SQL execution and comparison
  - evaluation_bird/spider: Dataset evaluation
  - grid_eval: Grid search evaluation
  - analysis: Method comparison and confidence analysis
  - method_comparison: Cross-method comparison
  - early_stop_analysis: Early stop analysis
  - test_unit: Unit tests
- preprocess/: Data preprocessing
  - input_seq: Input sequence construction
  - dataloader: Dataset loading
- logger/: Logging utilities

Note: Import from submodules directly to avoid circular imports.
  e.g., from utils.parser.llm import extract_sql_from_response
"""

# Only export submodule names, not functions (avoid deep import chains)
__all__ = [
    'parser',
    'eval',
    'preprocess',
    'logger',
]
