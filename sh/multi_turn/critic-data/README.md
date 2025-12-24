# Critic Data Generation

生成用于训练 SQL Critic 模型的数据。

## Pipeline 概览

```
raw/qwen3-4b.sh                        ← Step 1+2: 运行推理 + 数据生成
         │
         ├─ Phase 1: 并行 self-evolve   ← 8GPU 并行，shard 分片
         │
         └─ Phase 2: 数据生成
              ├─ for_critic.py         ← 从多 shard 提取+合并 → all_candidates.jsonl
              └─ filter_critic_data.py ← 过滤+分析 → critic_training.jsonl
         ↓                                                    │
         │                                                    ↓
         │                               critic-train/star/qwen3-4b.sh  ← STaR 训练
         │                                         │
         │                                         ├─ generate_rationalization.py
         │                                         ├─ format_training_data.py
         │                                         └─ LlamaFactory train
         ↓
annotation/annotate_all.sh             ← Step 2.5 (可选): 外部 LLM 标注 correct_target
         │
         └─ external_annotate.py       ← gemini-2.5-flash 标注 → annotated.jsonl
         ↓
critic-train/rl/qwen3-4b.sh            ← RL (GRPO) 训练
```

## 目录结构

```
sh/multi_turn/critic-data/
├── README.md                      # 本文件
├── raw/                           # 原始数据生成脚本
│   ├── qwen2.5-coder-3b.sh
│   ├── qwen2.5-coder-7b.sh
│   ├── qwen3-4b.sh
│   └── qwen3-30b.sh (TP=4)
└── annotation/                    # 外部 LLM 标注脚本
    └── annotate_all.sh

sh/multi_turn/critic-train/
└── star/                          # STaR 训练脚本
    ├── qwen2.5-coder-3b.sh
    ├── qwen2.5-coder-7b.sh
    ├── qwen3-4b.sh
    └── qwen3-30b.sh

data/critic-data/full/v3/synsql/origin/
├── qwen3-4b/
│   ├── all_candidates.jsonl       # 所有候选 (从 checkpoint 提取)
│   ├── annotated.jsonl            # 外部 LLM 标注后 (可选)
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

### Step 1+2: 运行 Pipeline (推理 + 数据生成)

每个脚本包含两个阶段：
- **Phase 1**: 8GPU 并行 self-evolve，生成 checkpoints
- **Phase 2**: 提取候选 + 构建训练数据

**单机运行 (默认，8 shards)**
```bash
# qwen2.5-coder-3b (tp=1, 8 shards)
bash sh/multi_turn/critic-data/raw/qwen2.5-coder-3b.sh

# qwen3-4b (tp=1, 8 shards)
bash sh/multi_turn/critic-data/raw/qwen3-4b.sh

# qwen3-30b (tp=4, 2 shards)
bash sh/multi_turn/critic-data/raw/qwen3-30b.sh
```

**多机运行 (更多 shards)**
```bash
# 机器 1
MACHINE_ID=0 NUM_MACHINES=2 bash sh/multi_turn/critic-data/raw/qwen3-4b.sh

# 机器 2 (同时运行)
MACHINE_ID=1 NUM_MACHINES=2 bash sh/multi_turn/critic-data/raw/qwen3-4b.sh

# 等所有机器完成后，Phase 2 会在 MACHINE_ID=0 上运行
```

**只运行 Phase 2 (跳过推理)**
```bash
SKIP_PHASE1=1 bash sh/multi_turn/critic-data/raw/qwen3-4b.sh
```

### Step 2.5 (可选): 外部 LLM 标注

使用外部 LLM (如 gemini-2.5-flash) 标注 correct_target，比规则方法更准确：

```bash
# 设置 API key
export OPENAI_API_KEY="your-api-key"

# 标注所有模型
bash sh/multi_turn/critic-data/annotation/annotate_all.sh

# 或标注单个模型
MODEL=qwen3-4b bash sh/multi_turn/critic-data/annotation/annotate_all.sh
```

标注配置：
- `MODEL_LLM`: LLM 模型名 (默认 gemini-2.5-flash)
- `BASE_URL`: API 地址 (默认 https://new.gptgod.cloud/v1)
- `WORKERS`: 并行数 (默认 4)

### Step 3: STaR 训练

```bash
bash sh/multi_turn/critic-train/star/qwen3-30b.sh
bash sh/multi_turn/critic-train/star/qwen3-4b.sh
```

STaR 训练脚本包含：
1. Rationalization: 同模型生成正确的 reasoning
2. Prepare: 转换为 LlamaFactory 格式
3. Train: SFT 训练

## 核心脚本说明

### for_critic.py - 提取+合并

从多个 shard checkpoint 并行提取所有候选，合并到一个文件：

```bash
python src/utils/parser/for_critic.py \
    --checkpoint-dir eval_tmp/inference/full/v3/qwen3-30b/origin/synsql \
    --output data/critic-data/.../all_candidates.jsonl \
    --num-shards 8 \
    --workers 8
```

功能：
- 自动遍历 shard_0 到 shard_N
- 并行提取加速
- 评估每个候选是否匹配 gold SQL

### filter_critic_data.py - 筛选+分析

筛选高分但错误的样本，添加正确标签：

```bash
python src/sql_repair/detector/data_gen/filter_critic_data.py \
    --input all_candidates.jsonl \
    --output critic_training.jsonl \
    --only-high-conf-wrong \
    --deduplicate
```

功能：
- 筛选 confidence >= 8 但 matches_gold = False
- 推断正确分数 (correct_score): -1/0/1 三档
- 推断修复目标 (correct_target)

### external_annotate.py - 外部 LLM 标注

使用外部 LLM 标注 correct_target (可选，更准确)：

```bash
python src/sql_repair/detector/data_gen/external_annotate.py \
    --input critic_training.jsonl \
    --output annotated.jsonl \
    --provider openai \
    --model gemini-2.5-flash \
    --base-url https://new.gptgod.cloud/v1 \
    --skip-correct
```

功能：
- 输入：`critic_training.jsonl` (raw 筛选后的高分但错样本)
- 输出：`annotated.jsonl` (新文件，带外部标注)
- 比较 pred_sql 与 gold_sql，识别主要差异
- 输出 annotated_target 和 annotated_reasoning
- 处理 SQL 语义等价问题

### format_training_data.py - 格式转换

转换为训练框架格式：

```bash
python src/sql_repair/detector/training/format_training_data.py \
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

### 外部标注后 (`annotated.jsonl`)

```json
{
  "...原始字段...",
  "annotated_target": "WHERE",
  "annotated_reasoning": "Missing WHERE clause filter for status='open'",
  "correct_target": "WHERE"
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
  "correct_score": 0,
  "correct_target": "WHERE"
}
```

**correct_score 三档：**
- `1`: matches_gold = True (正确)
- `0`: 结果错误但 SQL 有效 (wrong result)
- `-1`: 语法错误或执行错误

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

## 配置说明

### 并行脚本参数

| 模型 | TP_SIZE | SHARDS/MACHINE | 单机 SHARDS |
|------|---------|----------------|-------------|
| qwen2.5-coder-3b | 1 | 8 | 8 |
| qwen2.5-coder-7b | 1 | 8 | 8 |
| qwen3-4b | 1 | 8 | 8 |
| qwen3-30b | 4 | 2 | 2 |

### 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `NUM_MACHINES` | 机器数量 | 1 |
| `MACHINE_ID` | 当前机器 ID (0-based) | 0 |
| `NUM_GPUS` | 每台机器 GPU 数 | 8 |
| `SKIP_PHASE1` | 跳过 Phase 1 | 0 |
| `SKIP_PHASE2` | 跳过 Phase 2 | 0 |

### 筛选参数 (filter_critic_data.py)

| 参数 | 说明 |
|------|------|
| `--only-high-conf-wrong` | 只保留高分(>=8)但错误的 (默认) |
| `--only-wrong` | 保留所有错误的 |
| `--min-confidence N` | 最低置信度 |
| `--deduplicate` | 按 (question, pred_sql) 去重 |

### 标注参数 (external_annotate.py)

| 参数 | 说明 |
|------|------|
| `--provider` | API 类型: openai / vllm |
| `--model` | 模型名 |
| `--base-url` | API 地址 |
| `--workers` | 并行请求数 |
| `--skip-correct` | 跳过已正确的样本 |

## 常见问题

### Q: 某个 shard 失败了怎么办？

手动重跑单个 shard：
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python src/self_evolve/run_sql_self_evolve.py \
    --model models/qwen3-30b --dataset synsql --split full \
    --output eval_tmp/inference/full/v3/qwen3-30b/origin/synsql/shard_0 \
    --shard-id 0 --num-shards 2 \
    --K 16 --final-K 16 --M 4 --T 4 --tp-size 4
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

### Q: 外部标注 vs 规则标注？

- **规则标注** (ClauseErrorDetector): 使用 sqlglot 解析，快速但不能处理语义等价
- **外部标注** (external_annotate.py): 使用 LLM，更准确但需要 API 调用

建议：先用规则标注，对关键样本再用外部标注校正。
