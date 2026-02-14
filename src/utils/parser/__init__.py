"""
Parser 模块 - LLM 输出解析

本模块提供从 LLM 响应中提取 SQL 和其他结构化信息的工具。

包含：
  - extract_sql_from_response(): 从 ```sql ``` 代码块或 <answer> 标签中提取 SQL
  - parse_score_and_target(): 解析 verifier 返回的 JSON（score + target）
  - get_exec_status_string(): 格式化执行结果供 prompt 使用
  - parse_args(): 解析命令行参数

注意：Checkpoint 提取工具已移至 multi_turn/trainer/detector/data_gen/:
  - extract_for_critic.py: 从多 shard checkpoint 提取 Critic 训练数据
  - sql_parser.py: SQL 结构解析（子句级别）
"""

from .llm import (
    extract_sql_from_response,
    get_exec_status_string,
    parse_score_and_target,
)

from prompt.critic import MUTATION_TARGETS

from .args import parse_args, create_parser

__all__ = [
    # LLM 响应解析
    'extract_sql_from_response',
    'get_exec_status_string',
    'parse_score_and_target',
    'MUTATION_TARGETS',
    # 命令行参数
    'parse_args',
    'create_parser',
]
