# Critic Data Generation

生成用于训练 SQL Critic 模型的数据。

## Pipeline 概览

```
synsql-debug/qwen3-4b-parallel-*.sh     ← Step 1: 运行推理，生成 checkpoint
         ↓
gen/qwen3-4b.sh → critic_data_gen.sh    ← Step 2: 数据生成（包含2步）
         │
         ├─ for_critic.py               ← 从多 shard 提取+合并 → all_candidates.jsonl
         │
         └─ build_critic_data.py        ← 过滤+分析 → critic_training.jsonl
         ↓
critic-train/star/qwen3-4b.sh           ← Step 3: STaR 训练
         │
         ├─ generate_rationalization.py ← 同模型生成正确 reasoning
         ├─ prepare_data.py             ← 格式转换 → LlamaFactory 格式
         └─ LlamaFactory train          ← SFT 训练
```

## 目录结构

```
sh/multi-turn/critic-data/
├── README.md                      # 本文件
├── critic_data_gen.sh             # 数据生成主脚本
├── gen/                           # 数据生成 wrapper
│   ├── qwen3-30b.sh
│   └── qwen3-4b.sh
└── synsql-debug/                  # 并行推理脚本
    ├── qwen3-4b-parallel-1.sh     # 4b 机器1 (shard 0-7)
    ├── qwen3-4b-parallel-2.sh     # 4b 机器2 (shard 8-15)
    ├── qwen3-30b-parallel-1.sh    # 30b 机器1 (shard 0-3)
    └── qwen3-30b-parallel-2.sh    # 30b 机器2 (shard 4-7)

sh/multi-turn/critic-train/
└── star/                          # STaR 训练脚本
    ├── qwen3-30b.sh
    └── qwen3-4b.sh

data/critic-data/full/v3/synsql/origin/
├── qwen3-4b/
│   ├── all_candidates.jsonl       # 所有候选 (从 checkpoint 提取)
│   └── critic_training.jsonl      # 筛选后 (高分但错)
└── qwen3-30b/
    └── ...

data/critic-train/
└── qwen3-4b/
    └── llamafactory/              # SFT 训练数据
        ├── train.json
        ├── val.json
        └── dataset_info.json
```

## 快速开始

### Step 1: 运行并行推理 (生成 checkpoints)

**qwen3-4b** (16 shards, tp=1)
```bash
# 机器 1 (shard 0-7)
bash sh/multi-turn/critic-data/synsql-debug/qwen3-4b-parallel-1.sh

# 机器 2 (shard 8-15，同时运行)
bash sh/multi-turn/critic-data/synsql-debug/qwen3-4b-parallel-2.sh
```

**qwen3-30b** (8 shards, tp=2)
```bash
# 机器 1 (shard 0-3)
bash sh/multi-turn/critic-data/synsql-debug/qwen3-30b-parallel-1.sh

# 机器 2 (shard 4-7，同时运行)
bash sh/multi-turn/critic-data/synsql-debug/qwen3-30b-parallel-2.sh
```

### Step 2: 生成训练数据

等所有 shard 完成后，运行数据生成脚本：

```bash
# 使用 wrapper 脚本 (推荐)
bash sh/multi-turn/critic-data/gen/qwen3-30b.sh
bash sh/multi-turn/critic-data/gen/qwen3-4b.sh

# 或者手动指定参数
MODEL=qwen3-30b bash sh/multi-turn/critic-data/critic_data_gen.sh
```

**可选参数:**
```bash
SKIP_EXTRACT=1   # 跳过 checkpoint 提取
SKIP_BUILD=1     # 跳过数据筛选
```

### Step 3: STaR 训练

```bash
bash sh/multi-turn/critic-train/star/qwen3-30b.sh
bash sh/multi-turn/critic-train/star/qwen3-4b.sh
```

STaR 训练脚本包含：
1. Rationalization: 同模型生成正确的 reasoning
2. Prepare: 转换为 LlamaFactory 格式
3. Train: SFT 训练

## 核心脚本说明

### for_critic.py - 提取+合并

从多个 shard checkpoint 并行提取所有候选，合并到一个文件：

```bash
python src/utils/extraction/for_critic.py \
    --checkpoint-dir eval_tmp/inference/full/v3/qwen3-30b/origin/synsql \
    --output data/critic-data/.../all_candidates.jsonl \
    --num-shards 8 \
    --workers 8
```

功能：
- 自动遍历 shard_0 到 shard_N
- 并行提取加速
- 评估每个候选是否匹配 gold SQL

### build_critic_data.py - 筛选+分析

筛选高分但错误的样本，添加正确标签：

```bash
python src/sql-repair/detector/build_critic_data.py \
    --input all_candidates.jsonl \
    --output critic_training.jsonl \
    --only-high-conf-wrong \
    --deduplicate
```

功能：
- 筛选 confidence >= 8 但 matches_gold = False
- 推断正确分数 (correct_score)
- 推断修复目标 (correct_target)

### prepare_data.py - 格式转换

转换为训练框架格式：

```bash
python src/sql-repair/detector/prepare_data.py \
    --input critic_training.jsonl \
    --output data/critic-train/qwen3-30b \
    --format llamafactory
```

功能：
- 生成 system/user/assistant prompt
- 支持 STaR rationalization
- 输出 LlamaFactory sharegpt 格式

## 数据格式

### 原始候选 (`all_candidates.jsonl`)

```json
{
  "prob_idx": 0,
  "shard_id": 0,
  "db_id": "...",
  "question": "Find all open crime reports",
  "gold_sql": "SELECT * FROM reports WHERE status='open'",
  "pred_sql": "SELECT * FROM reports",
  "confidence": 10,
  "verifier_scores": {"syntax": 10, "schema": 10, "logic": 10, "completeness": 10},
  "next_target": "NONE",
  "matches_gold": false
}
```

### Critic 训练数据 (`critic_training.jsonl`)

```json
{
  "question": "...",
  "pred_sql": "...",
  "gold_sql": "...",
  "matches_gold": false,
  "original_confidence": 10,
  "original_scores": {"syntax": 10, "logic": 10, ...},
  "correct_score": 4,
  "correct_target": "WHERE"
}
```

### LlamaFactory 格式 (`llamafactory/train.json`)

```json
{
  "conversations": [
    {"from": "system", "value": "You are a SQL quality evaluator..."},
    {"from": "human", "value": "Question: ...\n\nSQL Query:\n```sql\n...\n```"},
    {"from": "gpt", "value": "{\"scores\": {...}, \"target\": \"WHERE\", \"reasoning\": \"...\"}"}
  ]
}
```

## STaR Rationalization 说明

**为什么需要 Rationalization?**

原始数据中的 reasoning 来自模型自己的预测，可能是错误的：
- 模型说 "logic: 10, target: NONE"
- 但实际上 WHERE 子句缺失

**STaR 方法:**
1. 让**同一模型**看到 pred_sql 和 gold_sql
2. 基于 gold SQL 生成正确的 scores, target, reasoning
3. 用这个 rationalized 数据训练 critic

```
原始:     pred_sql + 模型错误的 reasoning → 训练出错误的 critic
STaR:     pred_sql + gold_sql → 模型生成正确 reasoning → 训练出正确的 critic
```

## 配置说明

### 并行脚本参数

| 模型 | TP_SIZE | SHARDS/MACHINE | NUM_SHARDS |
|------|---------|----------------|------------|
| qwen3-4b | 1 | 8 | 16 |
| qwen3-30b | 2 | 4 | 8 |

### 筛选参数 (build_critic_data.py)

| 参数 | 说明 |
|------|------|
| `--only-high-conf-wrong` | 只保留高分(>=8)但错误的 (默认) |
| `--only-wrong` | 保留所有错误的 |
| `--min-confidence N` | 最低置信度 |
| `--deduplicate` | 按 (question, pred_sql) 去重 |

## 常见问题

### Q: 某个 shard 失败了怎么办？

手动重跑单个 shard：
```bash
CUDA_VISIBLE_DEVICES=0,1 python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-30b --dataset synsql --split full \
    --output eval_tmp/inference/full/v3/qwen3-30b/origin/synsql/shard_0 \
    --shard-id 0 --num-shards 8 \
    --K 16 --final-K 16 --M 4 --T 4 --tp-size 2
```

### Q: 如何查看数据统计？

```bash
python -c "
import json
from collections import Counter
data = [json.loads(l) for l in open('data/critic-data/full/v3/synsql/origin/qwen3-30b/critic_training.jsonl')]
print(f'Total: {len(data)}')
print('Score:', Counter(d['correct_score'] for d in data))
print('Target:', Counter(d['correct_target'] for d in data))
"
```
