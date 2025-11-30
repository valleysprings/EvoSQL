# SQL Test-Time Scaling Enhancement Plan

## Overview

本文档描述如何通过**进化式训练**和**精细化错误检测**来改进 Text-to-SQL 的 Test-Time Scaling 效果。

### 核心问题
当前 V1-V3 方法的 Test-Time Scaling 效果不佳：
- V2: T>1 时平均损失 13.2%
- V3: 85.7% 情况下迭代导致性能下降
- 根本原因：**没有可靠的错误检测信号来指导 mutation**

### 解决思路
```
盲目 Mutation (当前)  →  Targeted Repair (目标)
                          ↑
              需要: 精确的 Clause-level 错误检测
                          ↑
              方法: Evolution-based 多轮训练 Error Detector
```

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        SQL Self-Evolve Pipeline v4                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   Agent 1    │    │   Agent 2    │    │   Agent 3    │                  │
│  │  Generator   │───▶│   Detector   │───▶│   Repairer   │                  │
│  │  (已有)      │    │  (新训练)     │    │  (新训练)     │                  │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
│         │                   │                    │                          │
│         ▼                   ▼                    ▼                          │
│   K 个候选 SQL         Clause-level         Targeted Fix                   │
│                        错误定位              定向修复                        │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                        Training Pipeline                                    │
│                                                                             │
│  Round 0: 收集 (question, pred_sql, gold_sql) pairs                        │
│      ↓                                                                      │
│  Round 1: 训练 Detector v1 (LoRA) → 检测错误 → 收集 repair pairs            │
│      ↓                                                                      │
│  Round 2: 训练 Repairer v1 → 生成修复 → 收集更难的 error cases               │
│      ↓                                                                      │
│  Round N: Evolution - Detector 和 Repairer 交替进化                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Part 1: Clause-Level Error Detector

### 1.1 目标

训练一个专门的模型，能够：
1. 判断 SQL 是否正确
2. 如果错误，定位到具体的 clause (SELECT/FROM/WHERE/JOIN/GROUP BY/ORDER BY)
3. 给出错误原因描述

### 1.2 输出格式

```json
{
  "is_correct": false,
  "clause_errors": [
    {
      "clause": "WHERE",
      "error_type": "wrong_operator",
      "description": "Should use >= instead of > for 'at least' condition",
      "original": "WHERE age > 25",
      "suggested": "WHERE age >= 25"
    },
    {
      "clause": "SELECT",
      "error_type": "missing_column",
      "description": "Missing 'name' column required by question",
      "original": "SELECT id, age",
      "suggested": "SELECT id, name, age"
    }
  ],
  "confidence": 0.85
}
```

### 1.3 训练数据构建

#### 数据来源
- BIRD train/dev (有 gold SQL)
- Spider train/dev (有 gold SQL)
- 现有模型生成的错误 SQL (自动标注)

#### 自动标注流程

```python
# src/sql-repair/data/build_clause_error_dataset.py

def build_clause_error_dataset(pred_sql: str, gold_sql: str, question: str) -> Dict:
    """
    自动对比 pred_sql 和 gold_sql，生成 clause-level 错误标注
    """
    errors = []

    # 1. 解析两个 SQL 为 AST
    pred_ast = parse_sql(pred_sql)
    gold_ast = parse_sql(gold_sql)

    # 2. 逐 clause 对比
    for clause in ['SELECT', 'FROM', 'WHERE', 'JOIN', 'GROUP_BY', 'ORDER_BY', 'HAVING']:
        pred_clause = extract_clause(pred_ast, clause)
        gold_clause = extract_clause(gold_ast, clause)

        if not clause_equivalent(pred_clause, gold_clause):
            error = {
                'clause': clause,
                'error_type': classify_error(pred_clause, gold_clause),
                'description': generate_description(pred_clause, gold_clause, question),
                'original': pred_clause,
                'suggested': gold_clause
            }
            errors.append(error)

    return {
        'question': question,
        'pred_sql': pred_sql,
        'gold_sql': gold_sql,
        'is_correct': len(errors) == 0,
        'clause_errors': errors
    }
```

#### 错误类型分类

```python
ERROR_TYPES = {
    'SELECT': [
        'wrong_columns',      # 选错列
        'missing_columns',    # 缺少列
        'extra_columns',      # 多余列
        'wrong_aggregation',  # 聚合函数错误 (COUNT vs SUM)
        'missing_distinct',   # 缺少 DISTINCT
    ],
    'FROM': [
        'wrong_table',        # 选错表
        'missing_table',      # 缺少表
    ],
    'WHERE': [
        'wrong_operator',     # 运算符错误 (> vs >=)
        'wrong_value',        # 值错误
        'wrong_column',       # 列错误
        'missing_condition',  # 缺少条件
        'extra_condition',    # 多余条件
        'wrong_logic',        # AND/OR 逻辑错误
    ],
    'JOIN': [
        'wrong_join_type',    # JOIN 类型错误
        'wrong_join_condition', # JOIN 条件错误
        'missing_join',       # 缺少 JOIN
    ],
    'GROUP_BY': [
        'wrong_grouping',     # 分组列错误
        'missing_grouping',   # 缺少分组
    ],
    'ORDER_BY': [
        'wrong_order',        # 排序方向错误
        'wrong_column',       # 排序列错误
    ],
    'HAVING': [
        'wrong_condition',    # HAVING 条件错误
    ]
}
```

### 1.4 模型训练

#### 基座模型选择
- **推荐**: Qwen2.5-Coder-3B (轻量，适合 LoRA)
- **备选**: Qwen2.5-7B (更强，但推理更慢)

#### LoRA 配置

```python
# finetuning/configs/detector_lora.yaml
lora:
  r: 16
  lora_alpha: 32
  target_modules:
    - q_proj
    - v_proj
    - k_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
  lora_dropout: 0.05
  task_type: CAUSAL_LM

training:
  learning_rate: 2e-4
  batch_size: 8
  gradient_accumulation_steps: 4
  num_epochs: 3
  warmup_ratio: 0.1
  weight_decay: 0.01
```

#### 训练数据格式

```json
{
  "instruction": "You are a SQL error detector. Analyze the following SQL query and identify any errors at the clause level.",
  "input": "Question: Find all employees with salary at least 50000\nSchema: employees(id, name, salary, dept_id)\nSQL: SELECT name FROM employees WHERE salary > 50000",
  "output": "{\"is_correct\": false, \"clause_errors\": [{\"clause\": \"WHERE\", \"error_type\": \"wrong_operator\", \"description\": \"Should use >= for 'at least' condition\", \"original\": \"salary > 50000\", \"suggested\": \"salary >= 50000\"}], \"confidence\": 0.9}"
}
```

---

## Part 2: Targeted Repairer

### 2.1 目标

给定错误定位，生成 **最小化修改** 的修复：
- 只修改被标记为错误的 clause
- 保持其他部分不变
- 输出修复后的完整 SQL

### 2.2 输入输出格式

**输入**:
```
Question: Find all employees with salary at least 50000
Schema: employees(id, name, salary, dept_id)
Original SQL: SELECT name FROM employees WHERE salary > 50000
Error Report:
  - WHERE clause: wrong_operator - Should use >= for 'at least' condition
```

**输出**:
```sql
SELECT name FROM employees WHERE salary >= 50000
```

### 2.3 训练数据

使用 Detector 的输出作为输入，gold SQL 作为目标：

```python
def build_repair_dataset(detector_output: Dict, gold_sql: str) -> Dict:
    """
    构建 repair 训练数据
    """
    return {
        'instruction': 'You are a SQL repair expert. Fix the identified errors.',
        'input': format_repair_input(
            question=detector_output['question'],
            schema=detector_output['schema'],
            pred_sql=detector_output['pred_sql'],
            error_report=detector_output['clause_errors']
        ),
        'output': gold_sql
    }
```

### 2.4 训练方法

使用 **GRPO** 而非 DPO：

```python
# finetuning/train_repairer_grpo.py

def compute_reward(repaired_sql: str, gold_sql: str, db_path: str) -> float:
    """
    计算 repair 的奖励
    """
    # 1. 执行正确性 (最重要)
    exec_match = check_execution_match(repaired_sql, gold_sql, db_path)

    # 2. 最小修改奖励 (鼓励保守修复)
    edit_distance = compute_sql_edit_distance(original_sql, repaired_sql)
    minimal_edit_bonus = 1.0 / (1 + edit_distance * 0.1)

    # 3. 语法正确性
    syntax_correct = check_syntax(repaired_sql)

    # 组合奖励
    reward = 0.0
    if exec_match:
        reward = 1.0 + minimal_edit_bonus * 0.2
    elif syntax_correct:
        reward = 0.3

    return reward
```

---

## Part 3: Evolution Training Loop

### 3.1 核心思想

Detector 和 Repairer 相互促进，迭代进化：

```
Round 1:
  - 用初始数据训练 Detector v1
  - Detector v1 检测出一批错误
  - 用这批数据训练 Repairer v1

Round 2:
  - Repairer v1 生成修复，部分成功部分失败
  - 失败案例成为 Detector v2 的 hard negative
  - 训练 Detector v2 (更强)
  - 用 Detector v2 的输出训练 Repairer v2

Round N:
  - 持续迭代，模型越来越强
```

### 3.2 详细流程

```python
# finetuning/evolution_train.py

class EvolutionTrainer:
    def __init__(self, base_model: str, train_data: List[Dict]):
        self.base_model = base_model
        self.train_data = train_data
        self.detector = None
        self.repairer = None

    def run_evolution(self, num_rounds: int = 3):
        for round_idx in range(num_rounds):
            print(f"\n{'='*60}")
            print(f"Evolution Round {round_idx + 1}")
            print(f"{'='*60}")

            # Step 1: 训练 Detector
            detector_data = self.prepare_detector_data(round_idx)
            self.detector = self.train_detector(detector_data, round_idx)

            # Step 2: 用 Detector 检测训练集
            detection_results = self.run_detection(self.train_data)

            # Step 3: 训练 Repairer
            repairer_data = self.prepare_repairer_data(detection_results)
            self.repairer = self.train_repairer(repairer_data, round_idx)

            # Step 4: 用 Repairer 修复，收集 hard cases
            repair_results = self.run_repair(detection_results)
            hard_cases = self.collect_hard_cases(repair_results)

            # Step 5: 评估
            self.evaluate(round_idx)

            # Step 6: 准备下一轮数据 (hard cases 加入训练)
            self.update_train_data(hard_cases)

    def collect_hard_cases(self, repair_results: List[Dict]) -> List[Dict]:
        """
        收集 hard cases:
        1. Detector 漏检的错误 (False Negative)
        2. Detector 误报的错误 (False Positive)
        3. Repairer 修复失败的案例
        """
        hard_cases = []

        for result in repair_results:
            # 修复后仍然执行不匹配
            if not result['repair_success']:
                hard_cases.append({
                    'type': 'repair_failure',
                    'data': result
                })

            # Detector 没检测到的错误
            if result['missed_errors']:
                hard_cases.append({
                    'type': 'detector_fn',
                    'data': result
                })

        return hard_cases
```

### 3.3 各轮次训练配置

```yaml
# finetuning/configs/evolution.yaml

evolution:
  num_rounds: 3

  round_1:
    detector:
      epochs: 3
      lr: 2e-4
      data_ratio: 1.0  # 使用全部初始数据
    repairer:
      method: grpo
      epochs: 2
      lr: 1e-4

  round_2:
    detector:
      epochs: 2
      lr: 1e-4  # 降低学习率
      hard_case_weight: 2.0  # 加权 hard cases
    repairer:
      method: grpo
      epochs: 2

  round_3:
    detector:
      epochs: 1
      lr: 5e-5
      hard_case_weight: 3.0
    repairer:
      method: drgrpo  # 使用更稳定的训练
      epochs: 2
```

---

## Part 4: Test-Time Inference Pipeline

### 4.1 新的推理流程

```python
# src/sql-repair/inference/pipeline.py

class SQLRepairPipeline:
    def __init__(self, generator, detector, repairer, max_repair_rounds: int = 3):
        self.generator = generator  # 现有的 SQL 生成模型
        self.detector = detector    # 训练好的 Error Detector
        self.repairer = repairer    # 训练好的 Repairer
        self.max_repair_rounds = max_repair_rounds

    def generate_and_repair(self, question: str, schema: str, K: int = 16) -> List[str]:
        """
        生成 K 个候选，然后逐个检测并修复
        """
        # Step 1: 生成初始候选
        candidates = self.generator.generate(question, schema, n=K)

        # Step 2: 对每个候选进行检测和修复
        final_candidates = []
        for sql in candidates:
            repaired_sql = self.detect_and_repair(question, schema, sql)
            final_candidates.append(repaired_sql)

        return final_candidates

    def detect_and_repair(self, question: str, schema: str, sql: str) -> str:
        """
        检测并修复单个 SQL
        """
        current_sql = sql

        for round_idx in range(self.max_repair_rounds):
            # 检测错误
            detection = self.detector.detect(question, schema, current_sql)

            # 如果没有错误，返回
            if detection['is_correct'] or detection['confidence'] < 0.5:
                break

            # 修复
            repaired = self.repairer.repair(
                question, schema, current_sql,
                detection['clause_errors']
            )

            # 检查修复是否有效
            if repaired == current_sql:
                break  # 修复没有改变，避免死循环

            current_sql = repaired

        return current_sql
```

### 4.2 早停策略

```python
def should_early_stop(self, candidates: List[str], question: str, schema: str) -> bool:
    """
    基于 Detector 一致性判断是否早停
    """
    # 对所有候选进行检测
    detections = [self.detector.detect(question, schema, sql) for sql in candidates]

    # 计算 "正确" 候选的比例
    correct_ratio = sum(1 for d in detections if d['is_correct']) / len(detections)

    # 如果大部分候选都被判定为正确，早停
    if correct_ratio > 0.8:
        return True

    # 如果所有候选的错误类型都相同，说明这是系统性问题，早停
    error_types = [tuple(e['clause'] for e in d['clause_errors']) for d in detections if not d['is_correct']]
    if len(set(error_types)) == 1:
        return True

    return False
```

---

## Part 5: 目录结构

```
SQL-R2/
├── finetuning/
│   ├── PLAN.md                          # 本文档
│   ├── configs/
│   │   ├── detector_lora.yaml           # Detector LoRA 配置
│   │   ├── repairer_grpo.yaml           # Repairer GRPO 配置
│   │   └── evolution.yaml               # Evolution 配置
│   ├── scripts/
│   │   ├── build_detector_data.py       # 构建 Detector 训练数据
│   │   ├── build_repairer_data.py       # 构建 Repairer 训练数据
│   │   ├── train_detector.py            # 训练 Detector
│   │   ├── train_repairer.py            # 训练 Repairer (GRPO)
│   │   └── evolution_train.py           # Evolution 主循环
│   └── data/
│       ├── detector_train.jsonl         # Detector 训练数据
│       ├── repairer_train.jsonl         # Repairer 训练数据
│       └── hard_cases/                  # Evolution 收集的 hard cases
│
├── src/
│   ├── sql-repair/
│   │   ├── __init__.py
│   │   ├── detector/
│   │   │   ├── __init__.py
│   │   │   ├── clause_detector.py       # Clause-level 错误检测
│   │   │   ├── sql_parser.py            # SQL 解析工具
│   │   │   └── error_types.py           # 错误类型定义
│   │   ├── repairer/
│   │   │   ├── __init__.py
│   │   │   ├── targeted_repair.py       # Targeted 修复
│   │   │   └── repair_prompt.py         # 修复 prompt 模板
│   │   ├── inference/
│   │   │   ├── __init__.py
│   │   │   └── pipeline.py              # 推理 pipeline
│   │   └── data/
│   │       ├── __init__.py
│   │       ├── build_clause_error_dataset.py
│   │       └── clause_comparator.py     # Clause 对比工具
│   │
│   └── self-evolve/
│       └── variants/
│           └── v4_repair.py             # 新的 V4 变体 (集成 repair)
```

---

## Part 6: 实施计划

### Phase 1: 基础设施 (Week 1)

| Task | 文件 | 描述 |
|------|------|------|
| 1.1 | `src/sql-repair/detector/sql_parser.py` | SQL 解析器，提取各 clause |
| 1.2 | `src/sql-repair/detector/error_types.py` | 定义错误类型枚举 |
| 1.3 | `src/sql-repair/data/clause_comparator.py` | Clause 对比逻辑 |
| 1.4 | `src/sql-repair/data/build_clause_error_dataset.py` | 自动标注脚本 |

### Phase 2: 数据构建 (Week 1-2)

| Task | 文件 | 描述 |
|------|------|------|
| 2.1 | `finetuning/scripts/build_detector_data.py` | 从 BIRD/Spider 构建数据 |
| 2.2 | `finetuning/data/detector_train.jsonl` | 生成训练数据 |
| 2.3 | 质量检查 | 人工检查 100 条数据质量 |

### Phase 3: Detector 训练 (Week 2)

| Task | 文件 | 描述 |
|------|------|------|
| 3.1 | `finetuning/configs/detector_lora.yaml` | 配置文件 |
| 3.2 | `finetuning/scripts/train_detector.py` | 训练脚本 |
| 3.3 | 训练 Round 1 Detector | 约 2-4 小时 |
| 3.4 | 评估 Detector | 检测准确率、召回率 |

### Phase 4: Repairer 训练 (Week 2-3)

| Task | 文件 | 描述 |
|------|------|------|
| 4.1 | `finetuning/scripts/build_repairer_data.py` | 构建修复数据 |
| 4.2 | `finetuning/configs/repairer_grpo.yaml` | GRPO 配置 |
| 4.3 | `finetuning/scripts/train_repairer.py` | GRPO 训练脚本 |
| 4.4 | 训练 Round 1 Repairer | 约 4-8 小时 |

### Phase 5: Evolution 循环 (Week 3-4)

| Task | 文件 | 描述 |
|------|------|------|
| 5.1 | `finetuning/scripts/evolution_train.py` | Evolution 主循环 |
| 5.2 | 运行 Round 2 | 收集 hard cases，训练 v2 |
| 5.3 | 运行 Round 3 | 继续进化 |
| 5.4 | 对比评估 | v1 vs v2 vs v3 |

### Phase 6: 集成和评估 (Week 4)

| Task | 文件 | 描述 |
|------|------|------|
| 6.1 | `src/sql-repair/inference/pipeline.py` | 推理 pipeline |
| 6.2 | `src/self-evolve/variants/v4_repair.py` | 集成到 self-evolve |
| 6.3 | BIRD 评估 | 对比 V1-V4 |
| 6.4 | Spider 评估 | 对比 V1-V4 |

---

## Part 7: 与现有架构的关系

### 现有 V3 架构

```
Round 0: Generate K candidates (elicit)
    ↓
Extract skeleton
    ↓
Round 1+: Mutation (by target: WHERE/SELECT/JOIN/...)
    ↓
LLM Verifier 打分
    ↓
选择 top-K
```

**问题**: LLM Verifier 不可靠，Mutation 没有具体错误信息指导

### 新 V4 架构

```
Round 0: Generate K candidates (elicit)
    ↓
Clause-level Error Detector (训练好的)
    ↓
对每个候选：
    - 如果 is_correct: 保留
    - 如果有错误: Targeted Repair (训练好的)
    ↓
执行结果一致性投票 (替代 LLM Verifier)
    ↓
选择 top-K
```

**改进**:
1. 用训练好的 Detector 替代 LLM Verifier
2. 用 Targeted Repair 替代盲目 Mutation
3. 用执行结果一致性替代置信度打分

---

## Part 8: 预期收益

基于文献和分析：

| 指标 | 当前 V3 | 预期 V4 | 来源 |
|------|---------|---------|------|
| BIRD pass@16 | 0.76 | 0.80+ | SQLCritic: +2-8% |
| Error Detection F1 | ~0.55 (LLM) | 0.78+ | SQLens: +25% |
| T>1 degradation | 85.7% | <30% | Targeted repair |

---

## 附录 A: 关键文献

1. **SQLCritic** (arXiv 2503.07996): Clause-wise 错误检测 + DPO 训练
2. **Reward-SQL** (arXiv 2505.04671): Chain-of-CTE + PRM for GRPO
3. **SQLens** (arXiv 2506.04494): 弱监督 Error Detection
4. **SQLFixAgent** (AAAI 2025): 多智能体修复框架

## 附录 B: 需要讨论的问题

1. 基座模型选择: Qwen2.5-3B vs 7B?
2. LoRA vs Full Finetune?
3. Evolution 轮数: 2轮 vs 3轮?
4. Detector 和 Repairer 是同一个模型还是分开?
