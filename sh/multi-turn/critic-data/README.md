# Critic Data Generation

生成用于训练 SQL Critic 模型的数据。支持两种训练方式：

- **SFT (推荐)**: 使用 STaR-style rationalization，同一模型基于 gold SQL 生成正确的 reasoning
- **RL**: 只需要 gold_target 作为 reward 信号，无需 reasoning

## Pipeline 概览

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Critic Training Data Pipeline                                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  Step 1: 并行推理生成 checkpoints                                         │
│    bash synsql-debug/qwen3-30b-parallel-*.sh                            │
│         ↓                                                                │
│  Step 2-4: 数据生成 (critic_data_gen.sh)                                 │
│    ├── Extract: 从 checkpoint 提取所有候选                                │
│    ├── Build: 筛选高分但错的样本                                          │
│    ├── [SFT] Rationalize: 同一模型生成正确的 reasoning (STaR)            │
│    └── Prepare: 转换为训练格式                                           │
│         ↓                                                                │
│  Step 5: 训练                                                            │
│    ├── SFT: bash train-critic/sft/qwen3-30b.sh                          │
│    └── RL:  bash train-critic/rl/qwen3-30b.sh                           │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## 目录结构

```
sh/multi-turn/critic-data/
├── README.md                      # 本文件
├── critic_data_gen.sh             # 数据生成主脚本 (合并 SFT/RL)
├── gen/                           # STaR 数据生成 wrapper
│   ├── qwen3-30b.sh
│   └── qwen3-4b.sh
└── synsql-debug/                  # 并行推理脚本
    ├── qwen3-4b-parallel-1.sh     # 4b 机器1 (shard 0-7)
    ├── qwen3-4b-parallel-2.sh     # 4b 机器2 (shard 8-15)
    ├── qwen3-30b-parallel-1.sh    # 30b 机器1 (shard 0-3)
    └── qwen3-30b-parallel-2.sh    # 30b 机器2 (shard 4-7)

data/critic-data/full/v3/synsql/origin/
├── qwen3-4b/
│   ├── all_candidates.jsonl       # 所有候选 (从 checkpoint 提取)
│   ├── critic_training.jsonl      # 筛选后 (高分但错)
│   └── rationalized_training.jsonl # STaR rationalized (SFT 用这个)
└── qwen3-30b/
    └── ...

data/critic-train/
├── qwen3-4b/
│   ├── llamafactory/              # SFT 训练数据
│   │   ├── train.json
│   │   ├── val.json
│   │   └── dataset_info.json
│   └── rl/                        # RL 训练数据
│       ├── train.jsonl
│       └── val.jsonl
└── qwen3-30b/
    └── ...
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

# RL 训练数据 (跳过 rationalization)
MODEL=qwen3-30b MODE=rl bash sh/multi-turn/critic-data/critic_data_gen.sh
```

**可选参数:**
```bash
# 跳过某些步骤
SKIP_EXTRACT=1   # 跳过 checkpoint 提取
SKIP_BUILD=1     # 跳过数据筛选
SKIP_RATIONAL=1  # 跳过 rationalization

# 自定义 GPU 内存利用率
RATIONAL_GPU_MEM=0.8
```

### Step 3: 训练

```bash
# SFT 训练 (推荐)
bash sh/multi-turn/train-critic/sft/qwen3-30b.sh

# RL 训练 (在 SFT 基础上)
bash sh/multi-turn/train-critic/rl/qwen3-30b.sh
```

## 数据格式

### 原始候选 (`all_candidates.jsonl`)

从 checkpoint 提取的完整数据：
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

筛选后的高分但错误样本：
```json
{
  "question": "...",
  "pred_sql": "...",
  "gold_sql": "...",
  "matches_gold": false,
  "original_confidence": 10,
  "original_scores": {"syntax": 10, "logic": 10, ...},
  "original_next_target": "NONE",
  "correct_score": 4,
  "correct_target": "WHERE"
}
```

### Rationalized 数据 (`rationalized_training.jsonl`)

STaR-style，同一模型生成的正确 reasoning：
```json
{
  ...同上...,
  "rationalized_scores": {"syntax": 10, "schema": 10, "logic": 5, "completeness": 8},
  "rationalized_target": "WHERE",
  "rationalized_reasoning": "Missing WHERE clause to filter for open reports."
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

**为什么用同一模型而不是更大的 teacher?**
- Self-rationalization: 模型从自己的错误中学习
- 避免 distribution shift
- 计算资源更少

## 配置说明

### 并行脚本参数

| 模型 | TP_SIZE | SHARDS/MACHINE | NUM_SHARDS |
|------|---------|----------------|------------|
| qwen3-4b | 1 | 8 | 16 |
| qwen3-30b | 2 | 4 | 8 |

### Rationalization 参数

| 模型 | TP | Batch Size |
|------|-----|------------|
| qwen3-30b | 8 | 128 |
| qwen3-4b | 1 | 64 |

### 筛选参数 (build_critic_data.py)

| 参数 | 说明 |
|------|------|
| `--only-high-conf-wrong` | 只保留高分(>=8)但错误的 (默认) |
| `--only-wrong` | 保留所有错误的 |
| `--min-confidence N` | 最低置信度 |
| `--deduplicate` | 按 (question, pred_sql) 去重 |

## 手动运行步骤

如果需要手动运行各步骤：

```bash
# Step 1: 提取候选
python src/utils/extraction/for_critic.py \
    --checkpoint-dir eval_tmp/inference/full/v3/qwen3-30b/origin/synsql \
    --output data/critic-data/full/v3/synsql/origin/qwen3-30b/all_candidates.jsonl \
    --num-shards 8

# Step 2: 筛选数据
python src/sql-repair/detector/build_critic_data.py \
    --input all_candidates.jsonl \
    --output critic_training.jsonl \
    --only-high-conf-wrong --deduplicate

# Step 3: STaR rationalization (同一模型)
python src/sql-repair/detector/generate_rationalization.py \
    --input critic_training.jsonl \
    --output rationalized_training.jsonl \
    --model models/qwen3-30b \
    --batch-size 128 --tensor-parallel 8

# Step 4: 准备训练格式
python src/sql-repair/detector/prepare_data.py \
    --input rationalized_training.jsonl \
    --output data/critic-train/qwen3-30b \
    --format all
```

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

### Q: Rationalization GPU 内存不够？

降低 GPU 内存利用率：
```bash
RATIONAL_GPU_MEM=0.6 bash sh/multi-turn/critic-data/gen/qwen3-30b.sh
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

### Q: SFT vs RL 选哪个？

- **SFT**: 推荐首选，使用 STaR rationalization，效果更好
- **RL**: 在 SFT 基础上进一步优化，需要更多计算资源
