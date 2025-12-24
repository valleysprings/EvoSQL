"""
Parser 模块 - 从各种来源解析/提取 SQL

本模块包含 5 个子模块，分为两大类：

================================================================================
一、SQL 解析工具（从 SQL 字符串中提取信息）
================================================================================

1. sql.py - SQL 结构解析（子句级别）
   --------------------------------
   用途：把一条 SQL 拆分成各个子句（SELECT/FROM/WHERE/JOIN/GROUP BY 等）
   使用场景：
     - 比较两条 SQL 的结构差异（哪个子句不一样）
     - 分析 SQL 复杂度（有多少个 JOIN、有没有子查询）
     - 定位 SQL 错误发生在哪个子句

   示例：
     输入: "SELECT name, age FROM users WHERE age > 18 ORDER BY name"
     输出: ParsedSQL(
         select_clause="name, age",
         from_clause="users",
         where_clause="age > 18",
         order_by_clause="name"
     )


2. value_extraction.py - SQL 值提取（字面值级别）
   --------------------------------------------
   用途：提取 SQL 中的字面值（字符串、数字），并用占位符替换
   使用场景：
     - 评估时忽略值的差异，只比较 SQL 结构
     - Value plugging：把 gold SQL 的值插入 pred SQL 再执行比较

   示例：
     输入: "SELECT * FROM users WHERE name = 'Alice' AND age = 25"
     输出:
       - query_tokens: ["SELECT", "*", "FROM", "users", "WHERE", "name", "=", "VALUE", "AND", "age", "=", "VALUE"]
       - values: {"'Alice'", "25"}

   与 sql.py 的区别：
     - sql.py 关注「结构」：这条 SQL 有哪些子句
     - value_extraction.py 关注「值」：这条 SQL 里有哪些字面值


================================================================================
二、Checkpoint 提取工具（从 .pkl 文件中提取候选 SQL）
================================================================================

self-evolve 运行时会保存 checkpoint（.pkl 文件），包含每个问题的所有候选 SQL。
这两个工具从 checkpoint 中提取候选，用于不同目的：

3. for_eval.py - 提取候选用于【评估】
   ----------------------------------
   输入：单个 checkpoint.pkl + 原始数据集 JSON
   输出：JSON 文件，包含每个问题的 top-k 候选 SQL

   用途：计算 pass@K 等评估指标

   特点：
     - 单 shard（单个 checkpoint 文件）
     - 只提取 top-k 候选（按置信度排序后的前 k 个）
     - 输出格式适合评估脚本


4. for_critic.py - 提取候选用于【Critic 训练】
   -------------------------------------------
   输入：多 shard checkpoint 目录（shard_0/, shard_1/, ...）
   输出：JSONL 文件，包含所有候选 SQL 及其标签

   用途：生成 Critic/Detector 模型的训练数据

   特点：
     - 多 shard（并行处理多个 checkpoint 目录）
     - 提取所有候选（不只是 top-k）
     - 每个候选都标注了 matches_gold（是否和 gold SQL 结果一致）
     - 丰富的元数据：confidence, verifier_scores, skeleton, source 等

   与 for_eval.py 的区别：
     | 维度 | for_eval | for_critic |
     |------|----------|------------|
     | 输入 | 单 shard | 多 shard |
     | 候选数量 | top-k | 全部 |
     | 输出格式 | JSON | JSONL |
     | 用途 | 评估指标 | 训练数据 |


================================================================================
三、LLM 输出解析
================================================================================

5. llm.py - LLM 响应解析
   ---------------------
   用途：从 LLM 的文本响应中提取 SQL 和其他结构化信息

   包含：
     - extract_sql_from_response(): 从 ```sql ``` 代码块或 <answer> 标签中提取 SQL
     - parse_score_and_target(): 解析 verifier 返回的 JSON（score + target）
     - get_exec_status_string(): 格式化执行结果供 prompt 使用


================================================================================
导出的函数
================================================================================
"""

from .llm import (
    extract_sql_from_response,
    get_exec_status_string,
    parse_score_and_target,
)

from .for_eval import (
    extract_checkpoint,
    extract_sql,
)

from .for_critic import (
    extract_from_checkpoint,
    extract_shard,
)

from .value_extraction import (
    extract_query_values,
    get_all_preds_for_execution,
    remove_distinct,
)

__all__ = [
    # LLM 响应解析
    'extract_sql_from_response',
    'get_exec_status_string',
    'parse_score_and_target',
    # Checkpoint 提取 - 评估用
    'extract_checkpoint',
    'extract_sql',
    # Checkpoint 提取 - Critic 训练用
    'extract_from_checkpoint',
    'extract_shard',
    # SQL 值提取
    'extract_query_values',
    'get_all_preds_for_execution',
    'remove_distinct',
]
