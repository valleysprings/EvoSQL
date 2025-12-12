# DSPy Prompt Optimization 规划

## 概述

本文档详细描述如何利用 DSPy 框架对 SQL-R2 项目中的 V1-V3 prompt 进行自动化优化。核心思路是利用 SQL-R1 训练数据（train.parquet）来优化 LLM 角色定义和 prompt 结构。

## 1. 数据资源

### 训练数据结构 (train.parquet)
```python
# 4000 条训练样本
{
    'db_id': str,           # 数据库标识
    'sql_complexity': str,  # 'Simple', 'Moderate', 'Complex'
    'question_style': str,  # 'Imperative', 'Interrogative' 等
    'question': str,        # 自然语言问题
    'external_knowledge': str,  # 外部知识（可选）
    'cot': str,             # Chain-of-Thought 推理过程
    'sql': str,             # Ground truth SQL
    'prompt': array,        # 完整 prompt（含 schema）
    'ability': str,         # 'logic', 'aggregation' 等
}
```

### 可利用的训练信号
1. **question → sql**: 输入输出对
2. **cot**: 高质量的推理链示例
3. **sql_complexity**: 可按复杂度分层优化
4. **ability**: 可按能力维度（logic, aggregation等）针对性优化

---

## 2. V1-V3 版本优化策略

### 2.1 V1 RSA - 当前角色定义

**现有角色**: "数据科学专家 - 分析聚合者"
```python
RSA_SQL_SYSTEM = (
    "You are a data science expert. Below, you are provided with a database schema "
    "and a natural language question. You are also given several candidate SQL queries..."
)
```

**DSPy 优化方向**:
- **角色签名优化**: 使用 `dspy.Signature` 定义 input/output 字段，让 DSPy 自动学习最优描述
- **Few-shot 示例**: 从 train.parquet 中选择具有代表性的聚合示例

**优化后的 DSPy Module**:
```python
class RSAAggregator(dspy.Module):
    """V1 RSA: 聚合多个候选SQL生成最优解"""

    class AggregateSignature(dspy.Signature):
        """根据数据库schema和多个候选SQL，聚合生成最优SQL"""

        schema: str = dspy.InputField(desc="数据库表结构定义")
        question: str = dspy.InputField(desc="用户的自然语言问题")
        candidates: list[str] = dspy.InputField(desc="候选SQL列表（可能有错误）")

        # 输出
        analysis: str = dspy.OutputField(desc="候选SQL的优缺点分析")
        improved_sql: str = dspy.OutputField(desc="聚合后的最优SQL查询")

    def __init__(self):
        self.aggregate = dspy.ChainOfThought(self.AggregateSignature)

    def forward(self, schema, question, candidates):
        return self.aggregate(schema=schema, question=question, candidates=candidates)
```

---

### 2.2 V2 Execution-Based - 当前角色定义

**现有角色**:
1. **Elicit**: "数据科学专家 - SQL生成者"
2. **Aggregation**: "SQL专家 - 执行反馈改进者"

**DSPy 优化方向**:
- **细分 Elicit 角色**: 根据 sql_complexity 使用不同的 prompt
- **执行反馈感知**: 让 DSPy 学习如何最好地利用执行状态信息

**优化后的 DSPy Module**:
```python
class SQLElicitor(dspy.Module):
    """V2 Elicit: 从问题生成初始SQL"""

    class ElicitSignature(dspy.Signature):
        """理解数据库schema，将自然语言问题转换为SQL查询"""

        schema: str = dspy.InputField(desc="数据库表结构，包含列名和数据类型")
        question: str = dspy.InputField(desc="用户问题")
        complexity_hint: str = dspy.InputField(desc="预估复杂度: Simple/Moderate/Complex")

        reasoning: str = dspy.OutputField(desc="SQL生成的推理过程")
        sql: str = dspy.OutputField(desc="生成的SQL查询")


class ExecutionAwareAggregator(dspy.Module):
    """V2 Aggregation: 基于执行反馈改进SQL"""

    class AggregateSignature(dspy.Signature):
        """分析候选SQL的执行结果，生成改进版本"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        candidates_with_exec: str = dspy.InputField(
            desc="候选SQL及其执行状态: [SYNTAX ERROR], [EMPTY RESULT], [HAS RESULT: N rows]"
        )

        error_analysis: str = dspy.OutputField(desc="语法错误和逻辑问题分析")
        success_patterns: str = dspy.OutputField(desc="成功候选的共同模式")
        improved_sql: str = dspy.OutputField(desc="改进后的SQL")
```

---

### 2.3 V3 Skeleton-Based - 当前角色定义（重点优化）

**现有角色**:
1. **Mutation**: "SQL专家 - 变异专家"
2. **ScoreAndTarget**: "SQL专家 - 评估诊断专家"
3. **Elicit**: 复用 V2

**当前 Mutation Targets (11种)**:
```
SELECT, FROM, JOIN, WHERE, GROUP_BY, HAVING,
ORDER_BY, LIMIT, AGGREGATION, DISTINCT, SUBQUERY, NONE
```

#### V3 细粒度优化方案

**思路**: 将每个 Mutation Target 定义为独立的 DSPy Module，允许针对性优化

```python
# ============================================================
# V3 细粒度 DSPy Modules
# ============================================================

class SkeletonScorer(dspy.Module):
    """V3 Score: 多维度评估SQL质量"""

    class ScoreSignature(dspy.Signature):
        """评估SQL查询的正确性和完整性"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        sql: str = dspy.InputField(desc="待评估的SQL")
        exec_status: str = dspy.InputField(desc="执行状态")

        syntax_score: int = dspy.OutputField(desc="语法正确性 1-10")
        schema_score: int = dspy.OutputField(desc="表/列使用正确性 1-10")
        logic_score: int = dspy.OutputField(desc="查询逻辑匹配度 1-10")
        completeness_score: int = dspy.OutputField(desc="答案完整性 1-10")
        issues: str = dspy.OutputField(desc="发现的问题列表")


class TargetSelector(dspy.Module):
    """V3 Target: 选择最需要改进的部分"""

    class SelectSignature(dspy.Signature):
        """根据评估结果，选择下一步mutation目标"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        sql: str = dspy.InputField()
        scores: str = dspy.InputField(desc="各维度评分")
        issues: str = dspy.InputField(desc="发现的问题")
        skeleton: str = dspy.InputField(desc="SQL骨架结构")

        analysis: str = dspy.OutputField(desc="问题原因分析")
        target: str = dspy.OutputField(
            desc="选择的mutation目标: SELECT/FROM/JOIN/WHERE/GROUP_BY/HAVING/ORDER_BY/LIMIT/AGGREGATION/DISTINCT/SUBQUERY/NONE"
        )
        reason: str = dspy.OutputField(desc="选择该目标的原因")


# ============================================================
# 11 个细粒度 Mutation Modules（每个 target 一个专门的优化器）
# ============================================================

class SelectMutator(dspy.Module):
    """专门优化 SELECT 子句的 Module"""

    class MutateSignature(dspy.Signature):
        """修复或改进 SELECT 子句"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        skeleton: str = dspy.InputField()
        previous_sql: str = dspy.InputField()
        issues: str = dspy.InputField(desc="SELECT相关的问题描述")

        column_analysis: str = dspy.OutputField(desc="需要的列分析")
        alias_check: str = dspy.OutputField(desc="别名使用检查")
        improved_sql: str = dspy.OutputField()


class WhereMutator(dspy.Module):
    """专门优化 WHERE 子句的 Module"""

    class MutateSignature(dspy.Signature):
        """修复或添加 WHERE 条件"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        skeleton: str = dspy.InputField()
        previous_sql: str = dspy.InputField()
        column_types: str = dspy.InputField(desc="相关列的数据类型")

        condition_analysis: str = dspy.OutputField(desc="需要的过滤条件分析")
        type_check: str = dspy.OutputField(desc="数据类型匹配检查（text需要引号，integer不需要）")
        improved_sql: str = dspy.OutputField()


class JoinMutator(dspy.Module):
    """专门优化 JOIN 的 Module"""

    class MutateSignature(dspy.Signature):
        """修复或添加 JOIN"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        skeleton: str = dspy.InputField()
        previous_sql: str = dspy.InputField()
        foreign_keys: str = dspy.InputField(desc="相关表的外键关系")

        table_analysis: str = dspy.OutputField(desc="需要连接的表分析")
        join_type_decision: str = dspy.OutputField(desc="JOIN类型选择: INNER/LEFT/RIGHT")
        join_condition: str = dspy.OutputField(desc="ON条件设计")
        improved_sql: str = dspy.OutputField()


class GroupByMutator(dspy.Module):
    """专门优化 GROUP BY 的 Module"""

    class MutateSignature(dspy.Signature):
        """修复或添加 GROUP BY"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        skeleton: str = dspy.InputField()
        previous_sql: str = dspy.InputField()

        aggregation_check: str = dspy.OutputField(desc="聚合函数使用检查")
        grouping_columns: str = dspy.OutputField(desc="需要分组的列")
        improved_sql: str = dspy.OutputField()


class AggregationMutator(dspy.Module):
    """专门优化聚合函数的 Module"""

    class MutateSignature(dspy.Signature):
        """修复或添加聚合函数"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        skeleton: str = dspy.InputField()
        previous_sql: str = dspy.InputField()

        required_metrics: str = dspy.OutputField(desc="问题要求的统计指标")
        function_choice: str = dspy.OutputField(desc="选择的聚合函数: COUNT/SUM/AVG/MAX/MIN")
        improved_sql: str = dspy.OutputField()


class SubqueryMutator(dspy.Module):
    """专门优化子查询的 Module"""

    class MutateSignature(dspy.Signature):
        """修复或添加子查询"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        skeleton: str = dspy.InputField()
        previous_sql: str = dspy.InputField()

        subquery_need_analysis: str = dspy.OutputField(desc="是否需要子查询及原因")
        subquery_placement: str = dspy.OutputField(desc="子查询位置: WHERE/FROM/SELECT")
        subquery_logic: str = dspy.OutputField(desc="子查询的逻辑设计")
        improved_sql: str = dspy.OutputField()


# 通用 Mutator（用于 ORDER_BY, LIMIT, HAVING, DISTINCT 等较简单的 target）
class GeneralMutator(dspy.Module):
    """通用 Mutation Module"""

    class MutateSignature(dspy.Signature):
        """根据指定目标修复SQL"""

        schema: str = dspy.InputField()
        question: str = dspy.InputField()
        skeleton: str = dspy.InputField()
        previous_sql: str = dspy.InputField()
        target: str = dspy.InputField(desc="mutation目标")
        instruction: str = dspy.InputField(desc="具体修复指令")

        analysis: str = dspy.OutputField(desc="问题分析")
        improved_sql: str = dspy.OutputField()
```

---

## 3. DSPy 优化流程

### 3.1 数据准备
```python
import dspy
import pandas as pd

def prepare_training_data():
    """从 train.parquet 准备 DSPy 训练数据"""
    df = pd.read_parquet('data/train.parquet')

    examples = []
    for _, row in df.iterrows():
        # 提取 schema（从 prompt 字段）
        prompt_content = row['prompt'][0]['content']
        schema = extract_schema_from_prompt(prompt_content)

        example = dspy.Example(
            schema=schema,
            question=row['question'],
            sql=row['sql'],
            cot=row['cot'],
            complexity=row['sql_complexity'],
            ability=row['ability']
        ).with_inputs('schema', 'question')

        examples.append(example)

    return examples
```

### 3.2 评估指标
```python
def sql_execution_metric(example, prediction):
    """基于执行结果的评估"""
    # 1. 语法正确性
    syntax_valid = check_syntax(prediction.sql)

    # 2. 结果匹配（需要数据库环境）
    result_match = execute_and_compare(
        prediction.sql,
        example.sql,
        db_path=f"databases/{example.db_id}.sqlite"
    )

    return syntax_valid and result_match


def execution_accuracy_metric(examples, predictions):
    """批量评估执行准确率"""
    correct = 0
    for ex, pred in zip(examples, predictions):
        if sql_execution_metric(ex, pred):
            correct += 1
    return correct / len(examples)
```

### 3.3 优化器配置
```python
from dspy.teleprompt import BootstrapFewShot, MIPRO

def optimize_v3_modules():
    """使用 DSPy 优化 V3 各模块"""

    # 准备数据
    train_examples = prepare_training_data()

    # 分层采样（按复杂度）
    simple_examples = [e for e in train_examples if e.complexity == 'Simple']
    complex_examples = [e for e in train_examples if e.complexity == 'Complex']

    # 配置 LLM
    lm = dspy.LM('openai/gpt-4o-mini')  # 或使用本地 vLLM
    dspy.configure(lm=lm)

    # 优化 Scorer
    scorer = SkeletonScorer()
    scorer_optimizer = BootstrapFewShot(
        metric=sql_execution_metric,
        max_bootstrapped_demos=4,
        max_labeled_demos=8
    )
    optimized_scorer = scorer_optimizer.compile(
        scorer,
        trainset=train_examples[:500]
    )

    # 优化各个 Mutator
    mutators = {
        'select': SelectMutator(),
        'where': WhereMutator(),
        'join': JoinMutator(),
        'group_by': GroupByMutator(),
        'aggregation': AggregationMutator(),
        'subquery': SubqueryMutator(),
    }

    optimized_mutators = {}
    for name, mutator in mutators.items():
        optimizer = MIPRO(
            metric=sql_execution_metric,
            num_candidates=10,
            init_temperature=1.0
        )
        optimized_mutators[name] = optimizer.compile(
            mutator,
            trainset=train_examples,
            num_trials=50
        )

    return optimized_scorer, optimized_mutators
```

---

## 4. V3 更细粒度的角色分解

### 4.1 当前 V3 角色 vs 优化后角色

| 当前 | 优化后 | 说明 |
|------|--------|------|
| 1 个 Mutation 角色 | 6+ 个专门 Mutator | 每个 clause 有专门的优化模块 |
| 1 个 ScoreAndTarget 角色 | 2 个独立角色 (Scorer + Selector) | 评分和目标选择解耦 |

### 4.2 V3 细粒度角色定义

```python
V3_ROLES = {
    # ============ 评估阶段 ============
    "scorer": {
        "name": "SQL 多维度评估专家",
        "system_prompt": """你是一位精通 SQL 的评估专家。
你的任务是从多个维度评估 SQL 查询的质量：
1. 语法正确性：SQL 是否能被 SQLite 解析
2. Schema 匹配：表名、列名是否与 schema 一致
3. 逻辑正确性：查询逻辑是否匹配问题意图
4. 完整性：是否回答了问题的所有部分

请给出 1-10 的评分，并详细说明发现的问题。""",
        "capabilities": ["syntax_check", "schema_validation", "logic_analysis", "completeness_check"]
    },

    "target_selector": {
        "name": "SQL 问题诊断专家",
        "system_prompt": """你是一位 SQL 问题诊断专家。
基于评估结果和 SQL 骨架，你需要判断：
1. 当前 SQL 的主要问题在哪个部分
2. 修复哪个部分能带来最大改进
3. 是否已经足够好（选择 NONE）

你的选择直接影响下一轮优化的方向。""",
        "capabilities": ["problem_diagnosis", "priority_ranking", "clause_analysis"]
    },

    # ============ Mutation 阶段（专门化角色）============
    "select_expert": {
        "name": "SELECT 子句专家",
        "system_prompt": """你是专门处理 SELECT 子句的 SQL 专家。
你的专长包括：
- 选择正确的输出列
- 设置合适的列别名
- 处理 DISTINCT 去重
- 使用正确的聚合函数
- 处理表达式和计算列""",
        "focus": "SELECT"
    },

    "from_join_expert": {
        "name": "表连接专家",
        "system_prompt": """你是专门处理表连接的 SQL 专家。
你的专长包括：
- 识别需要连接的表
- 选择正确的 JOIN 类型（INNER/LEFT/RIGHT）
- 设计正确的 ON 条件
- 理解外键关系
- 避免笛卡尔积""",
        "focus": ["FROM", "JOIN"]
    },

    "filter_expert": {
        "name": "过滤条件专家",
        "system_prompt": """你是专门处理 WHERE 和 HAVING 子句的 SQL 专家。
你的专长包括：
- 设计正确的过滤条件
- 处理 NULL 值比较
- 使用 IN/NOT IN/EXISTS
- 处理字符串匹配（LIKE）
- 区分 WHERE 和 HAVING 的使用场景
- 注意数据类型（text 需要引号，integer 不需要）""",
        "focus": ["WHERE", "HAVING"]
    },

    "grouping_expert": {
        "name": "分组聚合专家",
        "system_prompt": """你是专门处理 GROUP BY 和聚合函数的 SQL 专家。
你的专长包括：
- 确定正确的分组列
- 选择合适的聚合函数（COUNT/SUM/AVG/MAX/MIN）
- 确保 SELECT 列与 GROUP BY 一致
- 处理复杂的分组场景""",
        "focus": ["GROUP_BY", "AGGREGATION"]
    },

    "ordering_expert": {
        "name": "排序分页专家",
        "system_prompt": """你是专门处理 ORDER BY 和 LIMIT 的 SQL 专家。
你的专长包括：
- 确定正确的排序列
- 选择排序方向（ASC/DESC）
- 处理多列排序
- 设置正确的 LIMIT 值""",
        "focus": ["ORDER_BY", "LIMIT"]
    },

    "subquery_expert": {
        "name": "子查询专家",
        "system_prompt": """你是专门处理子查询的 SQL 专家。
你的专长包括：
- 判断是否需要子查询
- 选择子查询位置（WHERE/FROM/SELECT）
- 设计子查询逻辑
- 使用相关子查询 vs 非相关子查询
- 处理 EXISTS/IN + 子查询""",
        "focus": ["SUBQUERY"]
    }
}
```

---

## 5. 实现路线图

### Phase 1: 基础设施 (1-2周)
- [ ] 创建 `src/prompt/dspy_modules/` 目录
- [ ] 实现数据加载和预处理 (`data_loader.py`)
- [ ] 实现评估指标 (`metrics.py`)
- [ ] 配置 DSPy 与本地 vLLM 集成

### Phase 2: V1-V2 优化 (1周)
- [ ] 实现 V1 RSA 的 DSPy Module
- [ ] 实现 V2 Elicit/Aggregation 的 DSPy Modules
- [ ] 使用 BootstrapFewShot 优化
- [ ] A/B 测试对比效果

### Phase 3: V3 细粒度优化 (2-3周)
- [ ] 实现 SkeletonScorer 和 TargetSelector
- [ ] 实现 6 个专门的 Mutator Modules
- [ ] 使用 MIPRO 进行 prompt 优化
- [ ] 按复杂度分层优化
- [ ] 整合到现有 v3_skeleton.py

### Phase 4: 评估与迭代 (1周)
- [ ] 在 BIRD/Spider 上评估优化后的 prompts
- [ ] 分析不同复杂度的改进幅度
- [ ] 迭代优化效果不佳的模块

---

## 6. 文件结构规划

```
src/prompt/
├── __init__.py              # 现有
├── v1_rsa.py               # 现有
├── v2_execution.py         # 现有
├── v3_skeleton.py          # 现有
├── inference.py            # 现有
├── DSPY_OPTIMIZATION_PLAN.md  # 本文档
│
└── dspy_modules/           # 新增：DSPy 优化模块
    ├── __init__.py
    ├── config.py           # DSPy 配置（LM、优化器设置）
    ├── data_loader.py      # 从 parquet 加载训练数据
    ├── metrics.py          # SQL 执行评估指标
    │
    ├── v1/
    │   └── rsa_aggregator.py    # V1 DSPy Module
    │
    ├── v2/
    │   ├── elicitor.py          # V2 Elicit Module
    │   └── aggregator.py        # V2 Aggregation Module
    │
    ├── v3/
    │   ├── scorer.py            # 多维度评估
    │   ├── target_selector.py   # 目标选择
    │   ├── mutators/
    │   │   ├── __init__.py
    │   │   ├── select_mutator.py
    │   │   ├── where_mutator.py
    │   │   ├── join_mutator.py
    │   │   ├── group_by_mutator.py
    │   │   ├── aggregation_mutator.py
    │   │   ├── subquery_mutator.py
    │   │   └── general_mutator.py
    │   └── orchestrator.py      # V3 整体编排
    │
    └── optimize.py          # 主优化脚本
```

---

## 7. 关键代码示例

### 7.1 数据加载器
```python
# src/prompt/dspy_modules/data_loader.py

import dspy
import pandas as pd
from typing import List, Tuple
import re

def extract_schema_from_prompt(prompt_content: str) -> str:
    """从完整 prompt 中提取 Database Schema 部分"""
    schema_match = re.search(
        r'Database Schema:\s*(CREATE TABLE.*?)(?=External Knowledge|SQL Complexity|$)',
        prompt_content,
        re.DOTALL
    )
    if schema_match:
        return schema_match.group(1).strip()
    return ""


def load_training_data(
    parquet_path: str = 'data/train.parquet',
    complexity_filter: str = None,
    ability_filter: str = None,
    max_samples: int = None
) -> List[dspy.Example]:
    """
    加载训练数据为 DSPy Examples

    Args:
        parquet_path: parquet 文件路径
        complexity_filter: 按复杂度过滤 ('Simple', 'Moderate', 'Complex')
        ability_filter: 按能力过滤 ('logic', 'aggregation' 等)
        max_samples: 最大样本数

    Returns:
        DSPy Example 列表
    """
    df = pd.read_parquet(parquet_path)

    # 过滤
    if complexity_filter:
        df = df[df['sql_complexity'] == complexity_filter]
    if ability_filter:
        df = df[df['ability'] == ability_filter]
    if max_samples:
        df = df.head(max_samples)

    examples = []
    for _, row in df.iterrows():
        # 提取 schema
        prompt_content = row['prompt'][0]['content'] if isinstance(row['prompt'], (list, np.ndarray)) else str(row['prompt'])
        schema = extract_schema_from_prompt(prompt_content)

        example = dspy.Example(
            db_id=row['db_id'],
            schema=schema,
            question=row['question'],
            sql=row['sql'],
            cot=row.get('cot', ''),
            complexity=row['sql_complexity'],
            ability=row.get('ability', '')
        ).with_inputs('schema', 'question')

        examples.append(example)

    return examples


def split_train_dev(
    examples: List[dspy.Example],
    dev_ratio: float = 0.1
) -> Tuple[List[dspy.Example], List[dspy.Example]]:
    """划分训练集和验证集"""
    split_idx = int(len(examples) * (1 - dev_ratio))
    return examples[:split_idx], examples[split_idx:]
```

### 7.2 评估指标
```python
# src/prompt/dspy_modules/metrics.py

import dspy
from typing import Any
import sqlparse
import sqlite3
import hashlib

def normalize_sql(sql: str) -> str:
    """标准化 SQL 用于比较"""
    return sqlparse.format(
        sql,
        keyword_case='upper',
        strip_comments=True,
        reindent=True
    ).strip()


def check_syntax(sql: str) -> bool:
    """检查 SQL 语法是否正确"""
    try:
        parsed = sqlparse.parse(sql)
        return len(parsed) > 0 and parsed[0].get_type() != 'UNKNOWN'
    except:
        return False


def execute_sql(sql: str, db_path: str, timeout: float = 30.0):
    """执行 SQL 并返回结果"""
    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        cursor = conn.cursor()
        cursor.execute(sql)
        results = cursor.fetchall()
        conn.close()
        return results, None
    except Exception as e:
        return None, str(e)


def result_hash(results) -> str:
    """计算结果的 hash 用于比较"""
    if results is None:
        return ""
    # 排序并转为字符串
    sorted_results = sorted([str(row) for row in results])
    return hashlib.md5(str(sorted_results).encode()).hexdigest()


class ExecutionAccuracy(dspy.Metric):
    """基于执行结果的准确率指标"""

    def __init__(self, db_base_path: str = 'databases'):
        self.db_base_path = db_base_path

    def __call__(self, example: dspy.Example, prediction: Any) -> bool:
        # 获取预测的 SQL
        pred_sql = getattr(prediction, 'sql', '') or getattr(prediction, 'improved_sql', '')
        if not pred_sql:
            return False

        # 语法检查
        if not check_syntax(pred_sql):
            return False

        # 执行比较
        db_path = f"{self.db_base_path}/{example.db_id}/{example.db_id}.sqlite"

        pred_results, pred_error = execute_sql(pred_sql, db_path)
        gt_results, gt_error = execute_sql(example.sql, db_path)

        if pred_error or gt_error:
            return False

        # 比较结果
        return result_hash(pred_results) == result_hash(gt_results)


def syntax_accuracy(examples, predictions) -> float:
    """语法准确率"""
    correct = sum(1 for p in predictions if check_syntax(getattr(p, 'sql', '')))
    return correct / len(predictions) if predictions else 0.0
```

### 7.3 V3 Scorer Module
```python
# src/prompt/dspy_modules/v3/scorer.py

import dspy

class SkeletonScorer(dspy.Module):
    """V3 多维度 SQL 评估模块"""

    class ScoreSignature(dspy.Signature):
        """评估 SQL 查询的多维度质量

        输入一个 SQL 查询，从语法、schema匹配、逻辑、完整性四个维度进行评分。
        """

        schema: str = dspy.InputField(
            desc="数据库表结构定义，包含 CREATE TABLE 语句"
        )
        question: str = dspy.InputField(
            desc="用户的自然语言问题"
        )
        sql: str = dspy.InputField(
            desc="待评估的 SQL 查询"
        )
        exec_status: str = dspy.InputField(
            desc="SQL 执行状态: 'SUCCESS: N rows', 'SYNTAX ERROR: ...', 'EMPTY', 'TIMEOUT'"
        )

        # 评分输出
        syntax_score: int = dspy.OutputField(
            desc="语法正确性评分 (1-10): SQL 是否能被 SQLite 正确解析"
        )
        schema_score: int = dspy.OutputField(
            desc="Schema 匹配度评分 (1-10): 表名、列名是否与 schema 定义一致"
        )
        logic_score: int = dspy.OutputField(
            desc="逻辑正确性评分 (1-10): 查询逻辑是否正确回答了问题"
        )
        completeness_score: int = dspy.OutputField(
            desc="完整性评分 (1-10): 是否完整回答了问题的所有部分"
        )
        confidence: int = dspy.OutputField(
            desc="整体置信度 (1-10): 综合判断该 SQL 的正确概率"
        )
        issues: str = dspy.OutputField(
            desc="发现的问题列表，用分号分隔，如无问题则为 'None'"
        )

    def __init__(self):
        super().__init__()
        self.score = dspy.ChainOfThought(self.ScoreSignature)

    def forward(self, schema: str, question: str, sql: str, exec_status: str = "Not executed"):
        result = self.score(
            schema=schema,
            question=question,
            sql=sql,
            exec_status=exec_status
        )

        # 后处理：确保分数在 1-10 范围内
        for field in ['syntax_score', 'schema_score', 'logic_score', 'completeness_score', 'confidence']:
            try:
                value = getattr(result, field)
                value = max(1, min(10, int(value)))
                setattr(result, field, value)
            except:
                setattr(result, field, 5)  # 默认值

        return result
```

---

## 8. 下一步行动

1. **立即开始**: 创建 `src/prompt/dspy_modules/` 目录结构
2. **实现数据加载器**: 支持从 train.parquet 加载数据
3. **实现 V3 Scorer**: 作为第一个优化目标
4. **配置 DSPy**: 与现有 vLLM 基础设施集成
5. **运行初步优化**: 在小规模数据上验证流程

---

## 参考资料

- [DSPy 官方文档](https://dspy-docs.vercel.app/)
- [DSPy GitHub](https://github.com/stanfordnlp/dspy)
- SQL-R1 训练数据: `/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/data/train.parquet`
