# Debug Analysis Scripts

分析 verifier false positive 和 checkpoint 的工具脚本。

## 目录结构

```
sh/multi-turn/debug/
├── runtime/                 # 分析 debug.jsonl 日志
│   ├── analyze.sh          # 主分析脚本
│   ├── origin.sh           # 分析 origin 训练
│   ├── dapo.sh             # 分析 dapo 训练
│   ├── grpo.sh             # 分析 grpo 训练
│   ├── drgrpo.sh           # 分析 drgrpo 训练
│   └── all.sh              # 分析所有训练方法
│
├── checkpoints/             # 分析 checkpoint pkl 文件
│   ├── compare.sh          # 主比较脚本
│   ├── v3.sh               # 对比 v3 方法
│   ├── v3-overgen.sh       # 对比 v3-overgen 方法
│   ├── origin.sh           # 对比 origin 训练
│   └── single.sh           # 分析单个 checkpoint
│
└── README.md
```

## 快速使用

### 分析 debug.jsonl 日志

```bash
# 分析 origin 训练的所有模型（最常用）
bash sh/multi-turn/debug/runtime/origin.sh

# 带详细输出（显示每个问题的 SQL 和执行结果）
bash sh/multi-turn/debug/runtime/origin.sh -v

# 指定 LIMIT（默认200）
LIMIT=100 bash sh/multi-turn/debug/runtime/origin.sh -v

# 分析其他训练方法
bash sh/multi-turn/debug/runtime/dapo.sh
bash sh/multi-turn/debug/runtime/grpo.sh

# 分析所有训练方法
bash sh/multi-turn/debug/runtime/all.sh
```

### 分析 Checkpoint

```bash
# 对比 v3 方法所有 checkpoint
bash sh/multi-turn/debug/checkpoints/v3.sh

# 对比 origin 训练所有 checkpoint
bash sh/multi-turn/debug/checkpoints/origin.sh

# 指定 LIMIT
LIMIT=100 bash sh/multi-turn/debug/checkpoints/v3.sh
```

## 详细选项

### runtime/analyze.sh

```bash
# 环境变量
LIMIT=200          # 数据限制（默认200）
VERSION=v3         # 算法版本
DATASET=bird       # 数据集
TRAINING=origin    # 训练方法

bash sh/multi-turn/debug/runtime/analyze.sh [options]

选项:
  --prefix PREFIX      数据前缀 (默认: limit${LIMIT})
  --version VERSION    算法版本 (默认: v3)
  --dataset DATASET    数据集 (默认: bird)
  --training TRAINING  训练方法 (默认: origin)
  --model MODEL        指定模型
  --compare            跨模型比较模式
  -v, --verbose        显示详细 SQL 和执行结果
```

### checkpoints/compare.sh

```bash
# 环境变量
LIMIT=200          # 数据限制（默认200）
DATASET=bird       # 数据集

bash sh/multi-turn/debug/checkpoints/compare.sh [options]

选项:
  --base-dir DIR           checkpoint目录 (默认: eval_tmp/inference/limit${LIMIT})
  --filter-method METHOD   筛选方法 (v3, v3-overgen等)
  --filter-model MODEL     筛选模型 (qwen3-30b等)
  --filter-training TRAIN  筛选训练 (origin, dapo等)
  --no-eval                跳过SQL评估（快速模式）
  --diff                   生成差异分析
```

## 输出位置

- 日志分析结果: `logs/debug/analysis/{limit}/{version}/{dataset}/`
  - `{training}_comparison.json` - 基础 FP 比较数据
  - `{training}_comparison_complexity.json` - SQL 复杂度分析（sqlglot）
  - 例如: `logs/debug/analysis/limit200/v3/bird/origin_comparison.json`
- Checkpoint分析结果: `logs/debug/`

## Python 分析脚本

```
src/debug/
├── analyze_debug_log.py    # 分析 debug.jsonl，生成 comparison.json
└── sql_complexity.py       # SQL 复杂度分析（sqlglot）
```

### 单独运行分析脚本

```bash
# 1. 先生成 comparison.json
bash sh/multi-turn/debug/runtime/origin.sh

# 2. 单独运行 sqlglot 复杂度分析
python3 src/debug/sql_complexity.py logs/debug/analysis/limit200/v3/bird/origin_comparison.json
```

## 输出解读

### HIGH_CONF_NONE_WRONG
Verifier 给出高置信度 (>=8) 且判断为 NONE（无需修改），但实际执行结果错误。这是最重要的 false positive 类型。

### HIGH_CONF_MINORITY
高置信度候选，但结果与多数候选不一致。

### Common Wrong Problems
在所有配置中都出错的问题，代表"hard problems"。

### Unique Wrong Problems
只在特定配置中出错的问题，可能指示模型/训练特定的缺陷。

## SQL Complexity 分析指标（sqlglot）

| 指标 | 说明 |
|------|------|
| `num_tables` | 涉及的表数量 |
| `num_joins` | JOIN 数量 |
| `join_types` | JOIN 类型（INNER, LEFT, RIGHT等） |
| `num_aggregations` | 聚合函数数量 |
| `aggregations` | 聚合函数列表（COUNT, SUM, AVG, MAX, MIN） |
| `where_conditions` | WHERE 条件数量 |
| `having_conditions` | HAVING 条件数量 |
| `group_by_cols` | GROUP BY 列数 |
| `order_by_cols` | ORDER BY 列数 |
| `subqueries` | 子查询数量 |

### Pattern 类型

| Pattern | 说明 |
|---------|------|
| `missing_join` | Gold 有 JOIN，Pred 没有 |
| `extra_join` | Gold 没有 JOIN，Pred 有 |
| `agg_type_mismatch` | 聚合函数类型不匹配（如 SUM vs COUNT） |
| `wrong_agg_count` | 聚合函数数量不对 |
| `missing_where` | 缺少 WHERE 条件 |
| `missing_group_by` | 缺少 GROUP BY |
| `missing_having` | 缺少 HAVING |
| `null_result` | 结果包含 NULL |
| `count_zero` | COUNT 结果为 0（可疑） |
| `sql_comment_prefix` | SQL 以注释开头 |
