# Getting Started with SQL Self-Evolve

## 快速开始（3 步）

### 1. 快速测试（推荐第一次运行）

```bash
cd /mnt/shared-storage-user/formalverification-shared/jiawei/simple_pj_SQL/SQL-R2

# 快速测试 (10个样本, ~5分钟)
./src/self-evolve/quick_test.sh
```

这会：
- 使用 `models/qwen3-4b` 模型
- 在 Spider dev 的 10 个样本上测试
- 运行 2 次迭代 (T=2)
- 每次生成 4 个候选 (K=4)

### 2. 完整运行

```bash
# 使用默认配置运行完整的 Spider dev set
./src/self-evolve/example_run.sh
```

配置：
- 模型: `models/qwen3-4b` (可修改脚本选择其他模型)
- K=8, M=4, T=5
- Spider dev 全集 (~1000 samples)

### 3. 运行消融实验

```bash
# 对比不同 context window 设置
./src/self-evolve/sql_ablation_study.sh
```

## 文件说明

### 核心实现
- `self_aggregation.py` (19KB) - 核心算法实现，支持 code 和 SQL 两种任务

### SQL 专用脚本
- **`run_sql_self_evolve.py`** (16KB) - SQL self-evolve 主程序
  - 集成 Spider/BIRD 数据集加载
  - 集成 rewards/sql.py 评估
  - 支持所有超参数配置

### 运行脚本
- **`example_run.sh`** - 标准运行示例
- **`quick_test.sh`** - 快速测试 (10 samples)
- **`sql_ablation_study.sh`** - 消融实验 (对比 4 种 context window)

### 分析工具
- `analyze_results.py` - 结果分析和可视化

### 文档
- `README_SQL.md` - SQL 任务详细文档
- `README.md` - 通用文档 (code generation)
- `GETTING_STARTED.md` - 本文件

### 其他
- `__init__.py` - Python 包初始化
- `ablation_study.sh` - 通用消融实验 (code generation)
- `run_self_evolve.py` - 通用运行脚本 (code generation)

## 使用不同模型

编辑 `example_run.sh` 中的 `MODEL` 变量：

```bash
# 可用模型:
MODEL="models/qwen3-4b"           # 小，快速测试
MODEL="models/qwen3-30b"          # 大，最佳性能
MODEL="models/SQL7B"              # SQL-specific
MODEL="models/SQL3B"              # SQL-specific 小模型
MODEL="models/OmniSQL7B"          # OmniSQL
MODEL="models/Qwen2.5-Coder-7B-Instruct"
```

## 使用不同数据集

### Spider (推荐，简单)

```bash
python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset spider \
    --split dev \
    --output results/spider-test
```

### BIRD (复杂)

```bash
python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset bird \
    --split dev \
    --output results/bird-test
```

## 查看结果

### 查看指标

```bash
# 所有迭代
cat results/self-evolve-sql-test/metrics.jsonl

# 格式化输出最后一次迭代
tail -1 results/self-evolve-sql-test/metrics.jsonl | python -m json.tool
```

示例输出：
```json
{
  "mean_acc": 0.6,
  "pass_at_k": 0.8,
  "n_samples": 10,
  "iteration": 1,
  "K": 4,
  "M": 2,
  "context_window": 1
}
```

### 查看生成的 SQL

```python
import pickle

# 加载 checkpoint
data = pickle.load(open('results/self-evolve-sql-test/checkpoints/iter_1.pkl', 'rb'))

# 查看第一个问题
problem = data[0]
print(f"Question: {problem['question']}")
print(f"Gold SQL: {problem['gold_sql']}")
print(f"\nGenerated candidates:")
for i, candidate in enumerate(problem['candidates'][:2]):
    print(f"\n--- Candidate {i+1} ---")
    print(candidate[:300])  # 前300字符
```

### 对比不同实验

```bash
python src/self-evolve/analyze_results.py \
    --input results/self-evolve-sql-ablation
```

这会生成：
- 学习曲线图 (comparison.png)
- 对比表格
- 提升分析

## 超参数调优指南

### K (rollouts per iteration)

```bash
# 快速测试
--K 4   # 较少多样性，但快

# 标准
--K 8   # 推荐

# 高性能
--K 16  # 更多多样性，但慢
```

### M (samples for aggregation)

```bash
# 保守
--M 2   # 只从最好的候选中学习

# 标准
--M 4   # 推荐

# 激进
--M 8   # 包含更多噪声，可能降低质量
```

### T (iterations)

```bash
# 快速测试
--T 2

# 标准
--T 5   # 推荐

# 充分演化
--T 10  # 性能可能收敛或饱和
```

### context_window

```bash
# Markovian (默认)
--context-window 1

# Two-step memory
--context-window 2

# Full history
--context-window -1
```

## 性能基准

基于 Spider dev set (~1000 samples):

| 配置 | Pass@K | Mean Acc | 时间 (qwen3-4b) |
|------|--------|----------|-----------------|
| Iter 0 (baseline) | ~65% | ~40% | - |
| Iter 1 (K=8, M=4) | ~70% | ~45% | ~30 min |
| Iter 3 (K=8, M=4) | ~75% | ~50% | ~90 min |
| Iter 5 (K=8, M=4) | ~78% | ~52% | ~150 min |

**注**: 实际性能取决于模型、数据集复杂度等因素。

## 常见问题

### Q: 如何恢复中断的运行？

```bash
python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset spider \
    --output results/my-run \
    --resume  # 添加这个参数
```

### Q: GPU 内存不足怎么办？

1. 减少 tensor parallel size:
   ```bash
   --tp-size 2  # 而不是 4
   ```

2. 使用更小的模型:
   ```bash
   --model models/qwen3-4b  # 而不是 qwen3-30b
   ```

3. 减少 K:
   ```bash
   --K 4  # 而不是 8
   ```

### Q: 如何调试？

1. 使用 `--limit 10` 快速测试
2. 查看第一个 prompt (会在 iteration 0 打印)
3. 检查 checkpoint 文件
4. 查看 logs/reward_details/ (如果启用了详细日志)

### Q: 结果不理想怎么办？

1. **检查模型**: 确保模型在 NL2SQL 任务上有基础能力
2. **增加迭代次数**: T=5 → T=10
3. **调整采样温度**: temperature=1.0 → 0.7 (降低随机性)
4. **尝试不同 context window**: 1 → 2 或 -1
5. **检查数据集**: 确保 cache 文件正确加载

## 下一步

1. **快速测试**: 运行 `quick_test.sh` 验证环境
2. **完整运行**: 运行 `example_run.sh` 获得基准
3. **消融实验**: 运行 `sql_ablation_study.sh` 找最佳配置
4. **超参数调优**: 基于结果调整 K, M, T
5. **模型对比**: 尝试不同模型 (qwen3-4b vs SQL7B vs qwen3-30b)

## 技术支持

- 详细文档: `README_SQL.md`
- 算法细节: `self_aggregation.py` 注释
- 问题反馈: 检查代码注释或咨询项目维护者
