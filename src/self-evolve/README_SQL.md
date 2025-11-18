# Self-Evolve for SQL Generation

改进的自我演化策略，适配 NL2SQL (Natural Language to SQL) 任务。

## 核心改进

### 相比原始 eval_code.py

**原始方法** (eval_code.py for code generation):
- 每次只生成 1 个候选/采样组合
- 强制 Markovian（只保留最新一轮）
- 针对 Python 代码生成

**新方法** (SQL Self-Evolve):
- ✅ 使用 vLLM 的 `n=K` 一次性生成 K 个 SQL 查询
- ✅ Uniform sampling 保证采样多样性
- ✅ 可配置 context window（Markovian / 多步记忆 / 完整历史）
- ✅ SQL-specific aggregation prompt
- ✅ 集成 rewards/sql.py 的多维度评估

## SQL 任务特点

### 输入格式
```
Task Overview:
You are a data science expert...

Database Schema:
CREATE TABLE users (
    id INTEGER,
    name TEXT,
    email TEXT,
    ...
);
...

Question:
Find all users who registered in the last 30 days.

Output Format:
```sql
-- Your SQL query
```
```

### 输出格式
模型输出 SQL 查询在 ```sql ... ``` 代码块中。

### 评估指标
使用 `rewards/sql.py` 的 `compute_score` 函数，评估：
1. **Format Score** (±1): 输出格式是否正确
2. **Exec Score** (±2): SQL 是否可执行
3. **Result Score** (±3): 执行结果是否与 ground truth 匹配
4. **Length Score** (0-1.5): 输出长度奖励

## 快速开始

### 基本运行

```bash
# 使用示例脚本（推荐）
chmod +x src/self-evolve/example_run.sh
./src/self-evolve/example_run.sh

# 或直接运行
python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset spider \
    --split dev \
    --output results/self-evolve-sql/qwen3-4b \
    --K 8 --M 4 --T 5 \
    --context-window 1 \
    --temperature 1.0
```

### 可用模型

在 `models/` 目录下：
- `models/qwen3-30b` - Qwen3 30B (大模型)
- `models/qwen3-4b` - Qwen3 4B (小模型，快速测试)
- `models/SQL3B` - SQL-specific 3B
- `models/SQL7B` - SQL-specific 7B
- `models/OmniSQL7B` - OmniSQL 7B
- `models/Qwen2.5-Coder-3B-Instruct`
- `models/Qwen2.5-Coder-7B-Instruct`

### 快速测试（10个样本）

```bash
python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset spider \
    --split dev \
    --output results/test \
    --K 4 --M 2 --T 2 \
    --limit 10 \
    --temperature 1.0
```

## 完整参数说明

### 模型和数据集
- `--model`: 模型路径（如 `models/qwen3-4b`）
- `--dataset`: 数据集选择 (`spider`, `bird`)
- `--split`: 数据集划分 (`dev`, `train`)
- `--data-dir`: 数据集目录（默认自动设置）
- `--database-path`: 数据库路径（默认自动设置）
- `--limit`: 限制样本数（用于快速测试）

### Self-Evolve 超参数
- `--K`: 每次迭代生成的 rollout 数量 (默认: 8)
- `--M`: 从历史池采样的候选数量 (默认: 4)
- `--T`: 总迭代次数 (默认: 5)
- `--context-window`: 上下文窗口大小 (默认: 1)
  - `1`: Markovian (只保留当前)
  - `>1`: 多步记忆 (保留最近 N 轮)
  - `-1`: 完整历史 (保留所有)

### 生成参数
- `--temperature`: 采样温度 (默认: 1.0)
- `--max-tokens`: 最大生成 token 数 (默认: 2048)

### 模型参数
- `--tp-size`: Tensor Parallel 大小 (默认: 4)
- `--dtype`: 模型数据类型 (默认: bfloat16)
- `--seed`: 随机种子 (默认: 1234)

### 其他
- `--resume`: 从 checkpoint 恢复

## 运行消融实验

```bash
chmod +x src/self-evolve/sql_ablation_study.sh
./src/self-evolve/sql_ablation_study.sh
```

这会对比 4 种配置：
1. Markovian (context_window=1)
2. Two-step (context_window=2)
3. Three-step (context_window=3)
4. Full history (context_window=-1)

## 输出文件

```
output_dir/
├── checkpoints/
│   ├── iter_0.pkl
│   ├── iter_1.pkl
│   └── ...
└── metrics.jsonl
```

### 查看结果

```bash
# 查看所有迭代的指标
cat results/self-evolve-sql/qwen3-4b/metrics.jsonl

# 只看最后一次迭代
tail -1 results/self-evolve-sql/qwen3-4b/metrics.jsonl | python -m json.tool

# 对比不同实验
python src/self-evolve/analyze_results.py --input results/self-evolve-sql-ablation
```

## SQL Aggregation Prompt

```
You are a data science expert. Below, you are provided with a database schema
and a natural language question. You are also given several candidate SQL queries
that attempt to answer the question.

Some candidates may be incorrect or contain errors. Carefully analyze each candidate,
identify their strengths and weaknesses, and aggregate the useful ideas to produce
a single, high-quality SQL query.

[Database Schema and Question]

Candidate SQL queries (may contain mistakes):
---- Candidate 1 ----
SELECT ...

---- Candidate 2 ----
SELECT ...

Instructions:
- Analyze each candidate carefully
- Identify common patterns and differences
- Consider which approach best matches the question requirements
- Generate an improved SQL query that combines the best ideas
- Make sure to follow the output format with ```sql ``` tags

Now provide an improved and correct SQL query with your reasoning.
```

## 理论优势

### 相比 Self-Consistency (SQL)

Self-Consistency:
- 生成 N 个独立的 SQL 查询
- 通过投票或执行结果选择
- ❌ 查询之间没有信息传递

SQL Self-Evolve:
- ✅ 通过 aggregation 传递信息
- ✅ SQL 质量随迭代提升
- ✅ 可以修正语法错误和逻辑错误
- ✅ 更少的总样本数达到更好效果

### 预期效果

在 Spider/BIRD 数据集上：

1. **Iteration 0** (单次生成):
   - Pass@8 ~ 65-70%
   - Mean Acc ~ 40-45%

2. **Iteration 5** (经过5轮演化):
   - Pass@8 ~ 75-80% (+10-15%)
   - Mean Acc ~ 50-55% (+10%)

## 实现细节

### SQL-specific 特性

1. **Aggregation Prompt**: 专门为 SQL 设计，强调：
   - 分析数据库 schema
   - 理解查询语义
   - 识别语法/逻辑错误
   - 合并最佳实践

2. **Evaluation**: 使用 `rewards/sql.py` 的多维度评分
   - 不仅看执行结果
   - 还考虑格式、可执行性、长度

3. **Model Configuration**: 针对不同模型的 stop tokens
   - Qwen2.5/OmniSQL: `[151645]`
   - Qwen3: 使用 top_p/top_k

### 关键设计选择

1. **为什么 max_tokens=2048 而不是 8192？**
   - SQL 查询通常较短（50-200 tokens）
   - 减少生成时间
   - 避免过度冗长的解释

2. **为什么默认 K=8, M=4？**
   - K=8: 提供足够的多样性
   - M=4: 避免过多噪声候选
   - 平衡计算成本和性能

3. **为什么使用 Spider dev 而不是 train？**
   - Dev set 有 ground truth 可以评估
   - Train set 更大，适合完整训练后测试

## 示例配置

### 快速实验
```bash
--K 4 --M 2 --T 3 --limit 50
```
- 快速验证想法
- ~10 分钟完成

### 标准配置
```bash
--K 8 --M 4 --T 5
```
- 推荐用于大多数实验
- Spider dev 全集 ~2-3 小时

### 高性能配置
```bash
--K 16 --M 8 --T 10 --context-window 2
```
- 追求最优性能
- 需要更多 GPU 和时间

## 常见问题

### Q: 如何选择模型？

A:
- **快速测试**: `models/qwen3-4b` (小，快)
- **最佳性能**: `models/qwen3-30b` (大，慢，但效果好)
- **SQL-specific**: `models/SQL7B` (针对 SQL 优化)

### Q: Spider 还是 BIRD？

A:
- **Spider**: 更简单，适合快速实验
- **BIRD**: 更复杂，更真实，但更慢

### Q: context_window 设置多少？

A:
- **Markovian (1)**: 默认选择，内存友好
- **Two-step (2)**: 如果有足够内存，可以尝试
- **Full (-1)**: 小数据集（如 limit=50）时可用

### Q: 如何调试？

A:
1. 先用 `--limit 10` 快速测试
2. 查看第一个 prompt 和 response（iteration 0 会打印）
3. 检查 `checkpoints/iter_0.pkl` 中的候选
4. 查看 `metrics.jsonl` 追踪性能变化

## 文件结构

```
src/self-evolve/
├── self_aggregation.py       # 核心实现（通用）
├── run_sql_self_evolve.py    # SQL 专用脚本
├── example_run.sh            # 示例运行脚本
├── sql_ablation_study.sh     # SQL 消融实验
├── analyze_results.py        # 结果分析
├── README.md                 # 通用文档
└── README_SQL.md            # SQL 专用文档（本文件）
```

## 进一步优化

### 可能的改进方向

1. **Self-verification**:
   - 在采样前验证 SQL 可执行性
   - 过滤掉不可执行的候选

2. **Schema-aware sampling**:
   - 根据 schema 复杂度调整 M
   - 复杂 schema 采样更多候选

3. **Adaptive temperature**:
   - 前期高温度增加多样性
   - 后期低温度提高稳定性

4. **Query decomposition**:
   - 对复杂查询分步生成
   - 子查询独立演化后组合
