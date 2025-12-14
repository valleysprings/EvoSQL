# Debug Analysis Scripts

分析 checkpoint 的工具脚本。从 checkpoint 提取数据进行 false positive 分析和 SQL 复杂度分析。

## 目录结构

```
sh/multi-turn/debug/
├── compare_methods.sh    # 跨训练方法比较 (origin/dapo/drgrpo/grpo)
├── complexity.sh         # SQL 复杂度分析
└── README.md

src/debug/
├── analysis.py              # 分析工具 (CrossCompareAnalyzer + SQL Complexity)
├── clause_detector.py       # 子句级错误检测
├── error_types.py           # 错误类型定义
└── sql_parser.py            # SQL 解析工具

src/utils/extraction/
├── for_eval.py              # 单 shard 提取 (用于 pass@K 评估)
└── for_critic.py            # 多 shard 提取 (用于 critic 训练数据)
```

## 快速使用

### 跨方法比较

比较不同训练方法 (origin, dapo, drgrpo, grpo) 的 false positive 率：

```bash
# 比较 BIRD 数据集上的 v3 方法
bash sh/multi-turn/debug/compare_methods.sh

# 指定版本和数据集
VERSION=v3-overgen DATASET=spider bash sh/multi-turn/debug/compare_methods.sh

# 只比较特定方法
METHODS="origin dapo" bash sh/multi-turn/debug/compare_methods.sh
```

### SQL 复杂度分析

分析 checkpoint 中 SQL 的复杂度模式：

```bash
# 分析单个 checkpoint
bash sh/multi-turn/debug/complexity.sh \
    eval_tmp/inference/full/v3/qwen3-4b/origin/bird/M1/checkpoints/iter_0.pkl

# 限制分析数量
LIMIT=50 bash sh/multi-turn/debug/complexity.sh <checkpoint_path>
```

### 直接使用 Python

```bash
# 跨方法比较
cd /path/to/project
PYTHONPATH="$PWD/src/self-evolve:$PWD/src:$PYTHONPATH" python -m debug.analysis compare \
    --base-dir eval_tmp/inference/full/v3 \
    --dataset bird \
    --methods origin dapo drgrpo grpo

# SQL 复杂度分析
PYTHONPATH="$PWD/src/self-evolve:$PWD/src:$PYTHONPATH" python -m debug.analysis complexity \
    --checkpoint eval_tmp/inference/full/v3/qwen3-4b/origin/bird/M1/checkpoints/iter_0.pkl
```

## 输出位置

分析结果保存在：
- `logs/analysis/{version}/{dataset}/cross_compare_*.json`

## 分析指标

### False Positive 分析

| 指标 | 说明 |
|------|------|
| `false_positives` | 高置信度 (>=8) 但错误的候选数量 |
| `fp_rate` | False positive 率 |
| `always_fp` | 在所有配置中都错误的问题（hard problems） |
| `sometimes_fp` | 只在部分配置中错误的问题 |

### SQL Complexity 分析

| Pattern | 说明 |
|---------|------|
| `missing_join` | Gold 有 JOIN，Pred 没有 |
| `extra_join` | Gold 没有 JOIN，Pred 有 |
| `agg_type_mismatch` | 聚合函数类型不匹配 |
| `missing_where` | 缺少 WHERE 条件 |
| `missing_group_by` | 缺少 GROUP BY |
