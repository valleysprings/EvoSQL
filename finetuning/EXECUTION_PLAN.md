# SQL-Repair 执行计划

## 数据概览

### 训练数据
- **来源**: SynSQL
- **路径**: `data/train.parquet` (4000 samples), `data/test.parquet` (1000 samples)
- **特点**: 全部是 Complex SQL，logic 能力测试

### 数据字段
```
db_id           - 数据库 ID
question        - 自然语言问题
sql             - Gold SQL
prompt          - 完整 prompt (含 schema)
sql_complexity  - 复杂度 (全部是 Complex)
question_style  - 问题风格 (9 种)
cot             - Chain of Thought
reward_model    - 奖励模型信息
```

---

## 执行计划

### Phase 0: 错题收集 (Curriculum Learning 基础)
**目标**: 找出模型做错的题目，作为 finetuning 的重点

| Step | Task | 状态 |
|------|------|------|
| 0.1 | 对 train.parquet 运行基础模型推理 | ✅ (scripts ready) |
| 0.2 | 执行 SQL 并与 gold 对比，标记错题 | ✅ (scripts ready) |
| 0.3 | 分析错题分布 (按 question_style, db_id 等) | ✅ (scripts ready) |
| 0.4 | 生成错题集 `error_cases.jsonl` | ✅ (scripts ready) |

**脚本**:
- `finetuning/scripts/run_phase0.py` - 完整 Phase 0 流水线
- `finetuning/scripts/run_phase0.sh` - Shell 启动脚本
- `finetuning/scripts/inference_synsql.py` - SynSQL 推理脚本

**输出文件**:
- `finetuning/data/error_cases.jsonl` - 所有错题
- `finetuning/data/error_analysis.json` - 错误分析统计

---

### Phase 1: 构建 Detector 训练数据
**目标**: 从错题中构建 clause-level 错误检测训练数据

| Step | Task | 状态 |
|------|------|------|
| 1.1 | 对每个错题，对比 pred_sql 和 gold_sql | ✅ |
| 1.2 | 使用 ClauseErrorDetector 自动标注错误 | ✅ |
| 1.3 | 添加正确样本 (30% 比例平衡) | ✅ |
| 1.4 | 生成 detector_train.jsonl | ✅ |

**脚本**: `finetuning/scripts/build_detector_data.py`

**输出文件**:
- `finetuning/data/detector_train.jsonl`
- `finetuning/data/detector_eval.jsonl`

---

### Phase 2: 训练 Detector (LoRA)
**目标**: 训练 clause-level 错误检测模型

| Step | Task | 状态 |
|------|------|------|
| 2.1 | 配置 LoRA 参数 | ✅ (detector_lora.yaml) |
| 2.2 | 实现训练脚本 | ✅ |
| 2.3 | 训练 Detector v1 | ⬜ (需在训练机运行) |
| 2.4 | 评估检测准确率/召回率 | ⬜ |

**脚本**: `finetuning/scripts/train_detector.py`

**训练配置**:
- Base: Qwen2.5-Coder-3B-Instruct
- LoRA: r=16, alpha=32
- Epochs: 3
- LR: 2e-4

---

### Phase 3: 构建 Repairer 训练数据
**目标**: 从错题中构建修复训练数据

| Step | Task | 状态 |
|------|------|------|
| 3.1 | 使用 Detector 检测错误 | ✅ |
| 3.2 | 构建 (question, error_sql, error_report, gold_sql) pairs | ✅ |
| 3.3 | 生成 repairer_train.jsonl | ✅ |

**脚本**: `finetuning/scripts/build_repairer_data.py`

**输出文件**:
- `finetuning/data/repairer_train.jsonl`

---

### Phase 4: 训练 Repairer (GRPO)
**目标**: 训练 targeted repair 模型

| Step | Task | 状态 |
|------|------|------|
| 4.1 | 配置 GRPO 参数 | ✅ (repairer_grpo.yaml) |
| 4.2 | 实现 GRPO 训练脚本 | ✅ (使用 veRL) |
| 4.3 | 定义 reward function | ✅ |
| 4.4 | 训练 Repairer v1 | ⬜ (需在训练机运行) |

**脚本**: `finetuning/scripts/train_repairer.py`
**框架**: veRL (GRPO) 或 Transformers+PEFT (SFT fallback)

**Reward 设计**:
```python
reward = 0.0
if execution_match(pred, gold):
    reward += 1.0        # 执行结果匹配
if syntax_valid(pred):
    reward += 0.3        # 语法正确
if minimal_edit(pred, original):
    reward += 0.2        # 最小修改
```

---

### Phase 5: Evolution 训练
**目标**: Detector 和 Repairer 相互进化

| Step | Task | 状态 |
|------|------|------|
| 5.1 | 运行 Evolution Round 1 | ⬜ |
| 5.2 | 收集 hard cases | ⬜ |
| 5.3 | 运行 Evolution Round 2 | ⬜ |
| 5.4 | 运行 Evolution Round 3 | ⬜ |
| 5.5 | 对比各轮效果 | ⬜ |

---

### Phase 6: 集成到 Self-Evolve
**目标**: 将训练好的模型集成到 V4 变体

| Step | Task | 状态 |
|------|------|------|
| 6.1 | 实现 v4_repair.py | ⬜ |
| 6.2 | 在 BIRD 上测试 | ⬜ |
| 6.3 | 在 Spider 上测试 | ⬜ |
| 6.4 | 对比 V1-V4 效果 | ⬜ |

---

## 当前进度

### 已完成
- [x] 项目结构设计
- [x] sql-repair 模块框架
- [x] error_types.py (40+ 错误类型)
- [x] sql_parser.py (SQL 解析)
- [x] clause_detector.py (检测器框架)
- [x] targeted_repair.py (修复器框架)
- [x] 配置文件 (detector_lora.yaml, repairer_grpo.yaml)
- [x] evolution_train.py (Evolution 框架)

### 下一步: Phase 0
开始执行 Phase 0 - 错题收集

---

## 命令参考

### Phase 0: 错题收集
```bash
# Step 0.1: 运行推理
python src/inference/run_inference.py \
    --model models/qwen3-4b \
    --data data/train.parquet \
    --output finetuning/data/train_predictions.jsonl

# Step 0.2-0.4: 分析错题
python finetuning/scripts/collect_error_cases.py \
    --predictions finetuning/data/train_predictions.jsonl \
    --gold data/train.parquet \
    --output finetuning/data/error_cases.jsonl
```

### Phase 1: 构建 Detector 数据
```bash
python finetuning/scripts/build_detector_data.py \
    --error-cases finetuning/data/error_cases.jsonl \
    --output finetuning/data/detector_train.jsonl
```

### Phase 2: 训练 Detector
```bash
python finetuning/scripts/train_detector.py \
    --config finetuning/configs/detector_lora.yaml \
    --data finetuning/data/detector_train.jsonl \
    --output checkpoints/detector_v1
```

### Phase 4: 训练 Repairer (GRPO)
```bash
python finetuning/scripts/train_repairer.py \
    --config finetuning/configs/repairer_grpo.yaml \
    --data finetuning/data/repairer_train.jsonl \
    --output checkpoints/repairer_v1 \
    --method grpo
```

### Phase 5: Evolution
```bash
python finetuning/scripts/evolution_train.py \
    --num-rounds 3 \
    --initial-data finetuning/data/detector_train.jsonl \
    --output-dir checkpoints/evolution
```

---

## 文件清单

```
finetuning/
├── PLAN.md                    ✅ 总体设计文档
├── EXECUTION_PLAN.md          ✅ 本执行计划
├── configs/
│   ├── detector_lora.yaml     ✅ Detector 配置
│   └── repairer_grpo.yaml     ✅ Repairer 配置
├── scripts/
│   ├── run_phase0.py          ✅ Phase 0 完整流水线
│   ├── run_phase0.sh          ✅ Phase 0 Shell 脚本
│   ├── inference_synsql.py    ✅ SynSQL 推理脚本
│   ├── build_detector_data.py ✅ Phase 1 数据构建
│   ├── train_detector.py      ✅ Phase 2 Detector 训练
│   ├── build_repairer_data.py ✅ Phase 3 数据构建
│   ├── train_repairer.py      ✅ Phase 4 Repairer 训练
│   └── evolution_train.py     ✅ Phase 5 Evolution 训练
└── data/
    ├── error_cases.jsonl      ⬜ 待生成 (运行 Phase 0)
    ├── detector_train.jsonl   ⬜ 待生成 (运行 Phase 1)
    └── repairer_train.jsonl   ⬜ 待生成 (运行 Phase 3)

src/sql-repair/
├── __init__.py                ✅
├── detector/
│   ├── __init__.py            ✅
│   ├── error_types.py         ✅ (40+ 错误类型)
│   ├── sql_parser.py          ✅ (使用 sqlglot)
│   └── clause_detector.py     ✅ (规则/模型检测)
├── repairer/
│   ├── __init__.py            ✅
│   ├── repair_prompt.py       ✅
│   └── targeted_repair.py     ✅
├── data/                      ⬜ 待创建
└── inference/                 ⬜ 待创建

src/self-evolve/variants/
└── v4_repair.py               ⬜ Phase 6 待创建
```

---

## 训练机执行指南

> 以下所有命令需要在**训练机**上执行（需要 GPU 资源）

### 环境要求

```bash
# Python 依赖
pip install torch transformers peft datasets accelerate
pip install vllm sqlglot tqdm pandas pyarrow
pip install bitsandbytes  # 可选，用于量化训练

# veRL (用于 GRPO 训练)
pip install verl  # 或从源码安装
```

### 工作目录

```bash
cd /mnt/shared-storage-user/formalverification-shared/jiawei/simple_pj_SQL/SQL-R2
```

---

### Phase 0: 错题收集 (需要 GPU)

**方式 1: 使用 Shell 脚本**
```bash
# 使用 4 GPU 运行
./finetuning/scripts/run_phase0.sh \
    --model checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-GRPO-BASE/global_step_15_merged \
    --gpus 0,1,2,3,4,5,6,7

./finetuning/scripts/run_phase0.sh \
    --model models/qwen3-4b \
    --gpus 0,1,2,3,4,5,6,7
```

**方式 2: 直接运行 Python**
```bash
python finetuning/scripts/run_phase0.py \
    --model checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-GRPO-BASE/global_step_15_merged \
    --data data/train.parquet \
    --output-dir finetuning/data \
    --num-gpus 8 \
    --temperature 0.8
```

**预期输出**:
- `finetuning/data/error_cases.jsonl` - 错题集
- `finetuning/data/correct_cases.jsonl` - 正确样本
- `finetuning/data/error_analysis.json` - 错误分析统计

---

### Phase 1: 构建 Detector 数据 (CPU 即可)

```bash
python finetuning/scripts/build_detector_data.py \
    --error-cases finetuning/data/qwen3-4b/error_cases.jsonl \
    --correct-cases finetuning/data/qwen3-4b/correct_cases.jsonl \
    --output finetuning/data/qwen3-4b/detector_train.jsonl \
    --balance-ratio 0.5 \
    --format chat
```

**预期输出**:
- `finetuning/data/detector_train.jsonl` - 训练数据
- `finetuning/data/detector_eval.jsonl` - 评估数据

---

### Phase 2: 训练 Detector (需要 GPU)

**基础训练**:
```bash
python finetuning/scripts/train.py --task detector --method sft --num-gpus 8
```


**预期输出**:
- `checkpoints/detector_v1/final/` - 最终模型
- TensorBoard 日志在 `checkpoints/detector_v1/runs/`

---

### Phase 3: 构建 Repairer 数据 (CPU 即可)

```bash
python finetuning/scripts/build_repairer_data.py \
    --error-cases finetuning/data/qwen3-4b/error_cases.jsonl \
    --output finetuning/data/qwen3-4b/repairer_train.jsonl \
    --format chat
```

**预期输出**:
- `finetuning/data/repairer_train.jsonl` - 训练数据
- `finetuning/data/repairer_train_eval.jsonl` - 评估数据

---

### Phase 4: 训练 Repairer (需要 GPU)

**方式 1: GRPO 训练 (推荐，使用 veRL)**
```bash
python finetuning/scripts/train_repairer.py \
    --config finetuning/configs/repairer_grpo.yaml \
    --data finetuning/data/qwen3-4b/repairer_train.jsonl \
    --output checkpoints/repairer_qwen3_4b_v1 \
    --method grpo
```

**方式 2: SFT 训练**
```bash
python finetuning/scripts/train.py --task repairer --method sft --num-gpus 8

```

**预期输出**:
- `checkpoints/repairer_v1/final/` - 最终模型

---

### Phase 5: Evolution 训练 (需要 GPU)

```bash
python finetuning/scripts/evolution_train.py \
    --num-rounds 3 \
    --initial-data finetuning/data/qwen3-4b/detector_train.jsonl \
    --output-dir checkpoints/evolution

```

**预期输出**:
- `checkpoints/evolution/round_1/` - 第 1 轮模型
- `checkpoints/evolution/round_2/` - 第 2 轮模型
- `checkpoints/evolution/round_3/` - 第 3 轮模型
- `checkpoints/evolution/metrics.json` - 各轮效果对比

---

### Phase 6: 集成与评估 (需要 GPU)

```bash
# 待实现: v4_repair.py
# 在 BIRD 上评估
python src/self-evolve/run_sql_self_evolve.py \
    --variant v4_repair \
    --detector-path checkpoints/evolution/round_3/detector \
    --repairer-path checkpoints/evolution/round_3/repairer \
    --dataset bird \
    --output results/v4_bird.json

# 在 Spider 上评估
python src/self-evolve/run_sql_self_evolve.py \
    --variant v4_repair \
    --dataset spider \
    --output results/v4_spider.json
```

---

### 快速执行 (一键运行全流程)

```bash
#!/bin/bash
# run_all_phases.sh

set -e
cd /mnt/shared-storage-user/formalverification-shared/jiawei/simple_pj_SQL/SQL-R2

echo "===== Phase 0: Error Collection ====="
python finetuning/scripts/run_phase0.py \
    --model checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-GRPO-BASE/global_step_15_merged \
    --data data/train.parquet \
    --output-dir finetuning/data \
    --num-gpus 4

echo "===== Phase 1: Build Detector Data ====="
python finetuning/scripts/build_detector_data.py \
    --error-cases finetuning/data/error_cases.jsonl \
    --correct-cases finetuning/data/correct_cases.jsonl \
    --output finetuning/data/detector_train.jsonl

echo "===== Phase 2: Train Detector ====="
python finetuning/scripts/train_detector.py \
    --config finetuning/configs/detector_lora.yaml \
    --data finetuning/data/detector_train.jsonl \
    --output checkpoints/detector_v1

echo "===== Phase 3: Build Repairer Data ====="
python finetuning/scripts/build_repairer_data.py \
    --error-cases finetuning/data/error_cases.jsonl \
    --output finetuning/data/repairer_train.jsonl

echo "===== Phase 4: Train Repairer ====="
python finetuning/scripts/train_repairer.py \
    --config finetuning/configs/repairer_grpo.yaml \
    --data finetuning/data/repairer_train.jsonl \
    --output checkpoints/repairer_v1 \
    --method sft  # 先用 SFT，后续可改 grpo

echo "===== Phase 5: Evolution ====="
python finetuning/scripts/evolution_train.py \
    --num-rounds 3 \
    --output-dir checkpoints/evolution

echo "===== All Phases Complete! ====="
```

---

### GPU 资源需求

| Phase | GPU 数量 | 显存需求 | 预计时间 |
|-------|---------|---------|---------|
| Phase 0 | 4-8 | 24GB/GPU | ~1-2h |
| Phase 1 | 0 (CPU) | - | ~5min |
| Phase 2 | 1-2 | 16GB+ | ~2-4h |
| Phase 3 | 0 (CPU) | - | ~5min |
| Phase 4 (SFT) | 1-2 | 16GB+ | ~2-4h |
| Phase 4 (GRPO) | 4+ | 24GB/GPU | ~8-12h |
| Phase 5 | 4+ | 24GB/GPU | ~24h (3 rounds) |

---

### 常见问题

**Q: CUDA out of memory**
```bash
# 使用 4-bit 量化
python finetuning/scripts/train_detector.py --use-4bit ...

# 或减小 batch size (修改 yaml 配置)
# per_device_train_batch_size: 2
# gradient_accumulation_steps: 8
```

**Q: veRL 不可用**
```bash
# 自动 fallback 到 SFT
python finetuning/scripts/train_repairer.py --method sft ...
```

**Q: 如何查看训练进度**
```bash
# TensorBoard
tensorboard --logdir checkpoints/detector_v1

# 或查看日志
tail -f checkpoints/detector_v1/trainer_state.json
```
