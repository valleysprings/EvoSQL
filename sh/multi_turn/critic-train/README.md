# SQL Critic/Detector Training

训练 SQL Critic 模型，学会准确评分和定位错误子句。

## 训练方法

### STaR 训练 (推荐)

使用 **STaR (Self-Taught Reasoner)** 方法，包含多轮迭代：

```bash
# 训练 qwen3-4b
bash sh/multi_turn/critic-train/star/qwen3-4b.sh

# 训练 qwen3-30b
bash sh/multi_turn/critic-train/star/qwen3-30b.sh
```

**STaR 训练流程：**
1. **Rationalization**: 同模型基于 gold SQL 生成正确的 reasoning
2. **Rejection Sampling**: 只保留正确的 rationalization
3. **SFT Training**: 使用过滤后的数据训练
4. **迭代**: 重复 1-3 步骤多轮

### RL 训练 (可选)

在 STaR 基础上使用 GRPO 进一步优化：

```bash
bash sh/multi_turn/critic-train/rl/qwen3-4b.sh
```

## 完整流程

```
数据生成 (critic-data/)
         ↓
critic_training.jsonl (高分但错误的样本)
         ↓
train_star.py
    │
    ├─ Round 1:
    │   ├─ generate_rationalization.py  ← 生成正确 reasoning
    │   ├─ rejection sampling           ← 过滤错误的
    │   ├─ prepare_data.py              ← 转换格式
    │   └─ LlamaFactory SFT             ← 训练
    │
    ├─ Round 2: (基于 Round 1 模型)
    │   └─ ...
    │
    └─ Round N:
        └─ ...
         ↓
models/critic/qwen3-4b-star/  (LoRA adapter)
         ↓
merge_lora.sh
         ↓
models/critic/qwen3-4b-merged/  (完整模型)
```

## 目录结构

```
sh/multi_turn/critic-train/
├── README.md
├── merge_lora.sh             # 合并 LoRA adapter
├── star/                     # STaR 训练脚本
│   ├── qwen3-4b.sh
│   └── qwen3-30b.sh
└── rl/                       # RL 训练脚本 (可选)
    ├── qwen3-4b.sh
    └── qwen3-30b.sh

src/sql-repair/detector/
├── train_star.py             # STaR 训练主脚本
├── generate_rationalization.py  # 生成正确 reasoning
├── prepare_data.py           # 数据格式转换
├── build_critic_data.py      # 构建训练数据
└── merge_lora.py             # LoRA 合并脚本

data/
├── critic-data/              # 原始候选数据
│   └── full/v3/synsql/origin/{model}/
│       ├── all_candidates.jsonl
│       └── critic_training.jsonl
└── critic-train/             # 转换后的训练数据
    └── {model}/
        └── llamafactory/
            ├── train.json
            └── val.json

models/critic/
├── qwen3-4b-star/           # STaR LoRA adapter
├── qwen3-4b-merged/         # 合并后的完整模型
└── ...
```

## 模型输出格式

```json
{
  "scores": {
    "syntax": 10,
    "schema": 10,
    "logic": 4,
    "completeness": 6
  },
  "target": "WHERE",
  "reasoning": "SQL查询语法正确，但WHERE子句缺少必要的日期过滤条件..."
}
```

## 使用训练好的模型

```bash
# 使用合并后的 critic 模型 (推荐)
python src/self_evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --critic-model models/critic/qwen3-4b-merged \
    --dataset bird --split dev \
    --method v3 ...

# 或使用 LoRA adapter
python src/self_evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --critic-model models/critic/qwen3-4b-star \
    ...
```

## 训练配置

### STaR 配置

| 参数 | 4b | 30b |
|------|-----|------|
| TP (generation) | 2 | 8 |
| Gen batch size | 128 | 64 |
| Train batch size | 4 | 2 |
| Grad accum | 4 | 8 |
| LoRA rank | 64 | 64 |
| Epochs per round | 1 | 1 |
| Rounds | 3 | 3 |

### 环境变量

```bash
NUM_ROUNDS=3      # STaR 迭代轮数
SKIP_RATIONAL=1   # 跳过 rationalization (使用已有数据)
```

## 依赖安装

```bash
pip install trl peft llamafactory
```
