# SQL Critic/Detector Training

训练 SQL Critic 模型，学会准确评分和定位错误子句。

## 训练方法

### 方法 1: SFT with STaR (推荐)

使用 **STaR (Self-Taught Reasoner)** 方法，模型学习输出带推理的 JSON：

```bash
# 训练 qwen3-4b (5099 样本)
bash sh/multi-turn/train-critic/train_sft.sh qwen3-4b

# 训练 qwen3-30b (14371 样本)
bash sh/multi-turn/train-critic/train_sft.sh qwen3-30b
```

**特点：**
- 使用 TRL (Transformer Reinforcement Learning) 框架
- LoRA fine-tuning
- 输出 JSON 格式 + reasoning
- 无需 LlamaFactory，避免版本冲突

### 方法 2: RL with GRPO

使用 **GRPO** 进一步优化，奖励函数：
- Target 正确: +1.0 (主要奖励)
- 分数合理 (不给 0 或 10): +0.2
- 输出有效 JSON: +0.1

```bash
# 先完成 SFT，然后 RL fine-tuning
bash sh/multi-turn/train-critic/train_rl.sh qwen3-4b
```

**特点：**
- 使用 veRL 框架
- 基于 SFT 模型继续训练
- 优化 target 准确率

## 数据流程

```
1. 数据收集 (已完成)
   eval_tmp/.../checkpoints/*.pkl
         ↓
2. 数据提取
   python src/utils/extraction/for_critic.py
         ↓
   data/critic-data/.../all_candidates.jsonl
         ↓
3. 数据筛选
   python src/sql-repair/detector/build_critic_data.py
         ↓
   data/critic-data/.../critic_training.jsonl (高分但错误的样本)
         ↓
4. 数据转换
   python src/sql-repair/detector/prepare_training_data.py
         ↓
   data/critic-train/{model}/sft/train.json  (TRL 格式)
   data/critic-train/{model}/rl/train.jsonl  (veRL 格式)
         ↓
5. 训练
   bash train_sft.sh / train_rl.sh
         ↓
   models/critic/{model}/  (LoRA adapter)
         ↓
6. 合并 adapter
   bash merge_lora.sh {model}
         ↓
   models/critic/{model}-merged/  (完整模型)
```

## 输出格式

### 训练数据格式

```json
{
  "question": "...",
  "pred_sql": "...",
  "exec_result": "...",
  "original_confidence": 10,
  "original_next_target": "NONE",
  "correct_score": 4,
  "correct_target": "WHERE"
}
```

### 模型输出格式 (JSON)

```json
{
  "scores": {
    "syntax": 10,
    "schema": 10,
    "logic": 4,
    "completeness": 6,
    "confidence": 4
  },
  "target": "WHERE",
  "reasoning": "SQL查询语法正确，但WHERE子句缺少必要的日期过滤条件..."
}
```

## 使用训练好的模型

```bash
# 使用合并后的 critic 模型 (推荐)
python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --critic-model models/critic/qwen3-4b-merged \
    --dataset bird --split dev \
    --method v3 ...

# 或使用 LoRA adapter (需要 peft)
python src/self-evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --critic-model models/critic/qwen3-4b \
    ...
```

`parse_score_and_target()` 函数已支持 JSON 格式解析。

## 目录结构

```
sh/multi-turn/train-critic/
├── train_sft.sh              # SFT 训练 (TRL, 输出 LoRA adapter)
├── merge_lora.sh             # 合并 LoRA adapter 到 base model
├── train_rl.sh               # RL 训练 (veRL/GRPO)
└── README.md

src/sql-repair/detector/
├── prepare_training_data.py  # 数据转换脚本
├── build_critic_data.py      # 构建训练数据
├── train_sft_trl.py          # TRL SFT 训练脚本
├── merge_lora.py             # LoRA 合并脚本
├── reward_function.py        # RL 奖励函数
└── train_critic.py           # 基础训练脚本

data/
├── critic-data/              # 原始候选数据
│   └── full/v3/synsql/origin/{model}/
│       ├── all_candidates.jsonl
│       └── critic_training.jsonl
└── critic-train/             # 转换后的训练数据
    └── {model}/
        ├── sft/train.json
        └── rl/train.jsonl

models/
├── critic/                   # SFT 模型
│   └── {model}/
└── critic-rl/                # RL 模型
    └── {model}/
```

## 依赖安装

```bash
# SFT (TRL + PEFT)
pip install trl peft

# RL (veRL)
pip install verl
```

## 训练配置

### SFT 配置 (TRL)

| 参数 | 4b | 30b |
|------|-----|------|
| LoRA rank | 64 | 64 |
| LoRA alpha | 128 | 128 |
| Batch size | 4 | 2 |
| Grad accum | 8 | 16 |
| Learning rate | 2e-5 | 2e-5 |
| Epochs | 3 | 3 |
| Max length | 2048 | 2048 |

### RL 配置 (GRPO)

| 参数 | 值 |
|------|-----|
| Samples per prompt | 4 |
| KL coef | 0.1 |
| Learning rate | 1e-6 |
| Episodes | 1000 |
