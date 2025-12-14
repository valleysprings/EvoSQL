# Critic Data Generation

生成用于训练 SQL Critic 模型的数据。从 self-evolve v3 的 checkpoint 中提取所有候选 SQL，筛选高分但错误的样本用于训练。

## 目录结构

```
sh/multi-turn/critic-data/
├── README.md                      # 本文件
├── build_critic_training.sh       # 构建训练数据的脚本
└── synsql/origin/
    ├── qwen3-4b-parallel-1.sh     # 4b 机器1 (shard 0-7)
    ├── qwen3-4b-parallel-2.sh     # 4b 机器2 (shard 8-15)
    ├── qwen3-30b-parallel-1.sh    # 30b 机器1 (shard 0-3)
    └── qwen3-30b-parallel-2.sh    # 30b 机器2 (shard 4-7)

data/critic-data/                  # 提取的数据
└── full/v3/synsql/origin/
    ├── qwen3-4b/
    │   ├── all_candidates.jsonl   # 所有候选 (从 checkpoint 提取)
    │   └── critic_training.jsonl  # 筛选后的训练数据
    └── qwen3-30b/
        └── ...
```

## 快速开始

### Step 1: 运行并行数据收集

**qwen3-4b** (16 shards, tp=1, 每机 8 个)
```bash
# 机器 1
bash sh/multi-turn/critic-data/synsql/origin/qwen3-4b-parallel-1.sh

# 机器 2 (同时运行)
bash sh/multi-turn/critic-data/synsql/origin/qwen3-4b-parallel-2.sh
```

**qwen3-30b** (8 shards, tp=2, 每机 4 个)
```bash
# 机器 1
bash sh/multi-turn/critic-data/synsql/origin/qwen3-30b-parallel-1.sh

# 机器 2 (同时运行)
bash sh/multi-turn/critic-data/synsql/origin/qwen3-30b-parallel-2.sh
```

### Step 2: 构建 Critic 训练数据

等所有 shard 完成后，运行构建脚本：

```bash
# qwen3-4b (默认 16 shards)
bash sh/multi-turn/critic-data/build_critic_training.sh

# qwen3-30b (8 shards)
MODEL=qwen3-30b NUM_SHARDS=8 bash sh/multi-turn/critic-data/build_critic_training.sh
```

该脚本执行两步：
1. **提取所有候选** - 从 checkpoint 提取所有 SQL 候选（包括 valid 和 invalid）
2. **筛选训练数据** - 筛选高分但错误的样本（confidence >= 8 且 matches_gold=False）

### Step 3: 训练 Detector

训练脚本位于 `sh/multi-turn/train-critic/`，详见 `train-critic/README.md`。

```bash
# 方法 1: SFT 训练 (推荐，使用 STaR + LlamaFactory)
bash sh/multi-turn/train-critic/train_sft.sh qwen3-4b
bash sh/multi-turn/train-critic/train_sft.sh qwen3-30b

# 方法 2: RL 训练 (在 SFT 基础上继续优化)
bash sh/multi-turn/train-critic/train_rl.sh qwen3-4b
```

## 数据格式

### 所有候选数据 (`all_candidates.jsonl`)

从 checkpoint 提取的完整数据：

```json
{
  "prob_idx": 0,
  "shard_id": 0,
  "db_id": "...",
  "question": "...",
  "gold_sql": "...",
  "pred_sql": "...",
  "skeleton": "...",
  "confidence": 10,
  "verifier_scores": {"syntax": 10, "schema": 10, "logic": 8, ...},
  "next_target": "NONE",
  "valid": true,
  "syntax_valid": true,
  "matches_gold": false,
  "exec_result": "[[...]]",
  "gold_result": "[[...]]",
  "source": "elicit",
  "mutation_target": "..."
}
```

### Critic 训练数据 (`critic_training.jsonl`)

筛选后的训练数据：

```json
{
  "question": "...",
  "pred_sql": "...",
  "skeleton": "...",
  "exec_result": "...",
  "gold_sql": "...",
  "matches_gold": false,
  "original_confidence": 10,
  "original_scores": {...},
  "original_next_target": "NONE",
  "correct_score": 4,
  "correct_target": "WHERE",
  "error_analysis": {...}
}
```

## 手动运行步骤

### 步骤 1: 从 checkpoint 提取候选

```bash
python src/utils/extraction/for_critic.py \
    --checkpoint-dir eval_tmp/inference/full/v3/qwen3-4b/origin/synsql \
    --output data/critic-data/full/v3/synsql/origin/qwen3-4b/all_candidates.jsonl \
    --num-shards 16 \
    --workers 8
```

### 步骤 2: 构建训练数据

```bash
# 只保留高分但错误的样本
python src/sql-repair/detector/build_critic_data.py \
    --input data/critic-data/full/v3/synsql/origin/qwen3-4b/all_candidates.jsonl \
    --output data/critic-data/full/v3/synsql/origin/qwen3-4b/critic_training.jsonl \
    --only-high-conf-wrong \
    --deduplicate

# 或者保留所有候选（更多数据）
python src/sql-repair/detector/build_critic_data.py \
    --input all_candidates.jsonl \
    --output all_training.jsonl \
    --only-wrong  # 只保留错误的，不限制置信度
```

## 配置说明

### 并行脚本参数

| 参数 | 4b | 30b | 说明 |
|------|-----|------|------|
| TP_SIZE | 1 | 2 | Tensor Parallel 大小 |
| NUM_GPUS | 8 | 8 | 每机 GPU 数 |
| SHARDS_PER_MACHINE | 8 | 4 | 每机 shard 数 |
| NUM_SHARDS | 16 | 8 | 总 shard 数 |

### 筛选参数

| 参数 | 说明 |
|------|------|
| `--min-confidence N` | 最低置信度 (默认 0 = 全部) |
| `--only-wrong` | 只保留错误的 (matches_gold=False) |
| `--only-valid` | 只保留语法正确的 |
| `--only-high-conf-wrong` | 只保留高分(>=8)但错误的 |
| `--deduplicate` | 按 (question, pred_sql) 去重 |

## 常见问题

### Q: 某个 shard 失败了怎么办？

手动重跑单个 shard：
```bash
CUDA_VISIBLE_DEVICES=0 python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b --dataset synsql --split full \
    --output eval_tmp/inference/full/v3/qwen3-4b/origin/synsql/shard_0 \
    --shard-id 0 --num-shards 16 \
    --K 16 --final-K 16 --M 4 --T 4 \
    --tp-size 1 --method v3
```

### Q: 如何查看数据统计？

```bash
python -c "
import json
from collections import Counter
data = [json.loads(l) for l in open('data/critic-data/full/v3/synsql/origin/qwen3-4b/critic_training.jsonl')]
print(f'Total: {len(data)}')
print('Score distribution:', Counter(d['correct_score'] for d in data))
print('Target distribution:', Counter(d['correct_target'] for d in data))
"
```

### Q: 数据量太少怎么办？

可以放宽筛选条件：
```bash
# 保留所有错误的，不限制置信度
python src/sql-repair/detector/build_critic_data.py \
    --input all_candidates.jsonl \
    --output more_training.jsonl \
    --only-wrong
```
