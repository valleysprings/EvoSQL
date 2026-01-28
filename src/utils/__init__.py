"""
Utils module for TTS2.

Structure:
- parser/: LLM 输出解析
  - llm: 从 LLM 响应中提取 SQL
- eval/: 评估工具
  - sql_execution: SQL 执行和比较
  - evaluation_bird/spider: 数据集评估
- preprocess/: 数据预处理
  - input_seq: 输入序列构建
  - dataloader: 数据集加载
- logger/: 日志工具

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
