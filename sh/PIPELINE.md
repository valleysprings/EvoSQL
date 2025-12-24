# TTS² Complete Pipeline Guide

本文档记录了项目的完整调用链，从推理到训练的所有步骤。

## 目录
1. [Pipeline 概览](#pipeline-概览)
2. [Multi_Turn Inference](#1-multi_turn-inference-自进化推理)
3. [Critic Data Generation](#2-critic-data-generation)
4. [Critic Training](#3-critic-training)
5. [Hybrid Evaluation](#4-hybrid-evaluation-双模型评估)
6. [Single-Turn Inference](#5-single_turn-inference-单轮推理)
7. [Quick Test Commands](#quick-test-commands)

---

## Pipeline 概览

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         TTS² COMPLETE PIPELINE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐     ┌──────────────────┐     ┌─────────────────────┐      │
│  │ Multi_Turn  │────▶│ Critic Data Gen  │────▶│   Critic Training   │      │
│  │  Inference  │     │                  │     │   (STaR / RL)       │      │
│  └─────────────┘     └──────────────────┘     └─────────────────────┘      │
│        │                                               │                    │
│        │                                               ▼                    │
│        │                                      ┌─────────────────────┐      │
│        │                                      │   Merge LoRA        │      │
│        │                                      └─────────────────────┘      │
│        │                                               │                    │
│        ▼                                               ▼                    │
│  ┌─────────────┐                              ┌─────────────────────┐      │
│  │  Evaluate   │◀────────────────────────────│  Hybrid Evaluation  │      │
│  └─────────────┘                              └─────────────────────┘      │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Single-Turn Inference (Baseline - 独立流程)                            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Multi_Turn Inference (自进化推理)

### 调用链

```
sh/multi_turn/standard/{dataset}/{method}/{model}.sh
    │
    ├── source sh/multi_turn/common_config.sh
    │       └── 设置 VERSION, LIMIT, METHOD_ARGS
    │
    └── python src/self_evolve/run_sql_self_evolve.py
            │
            ├── src/self_evolve/base/base_evolve.py     (基类)
            ├── src/self_evolve/base/candidate_pool.py  (候选管理)
            ├── src/self_evolve/base/checkpoint.py      (检查点)
            ├── src/self_evolve/base/context.py         (上下文)
            │
            └── variants/ (根据 --method 选择)
                ├── v1_rsa.py      ← src/prompt/v1_rsa.py
                ├── v2_exec.py     ← src/prompt/v2_exec.py
                └── v3_hybrid.py   ← src/prompt/v3_hybrid.py
```

### Shell 脚本

| 脚本 | 说明 |
|------|------|
| `sh/multi_turn/standard/bird/origin/qwen3-4b.sh` | 单模型推理 |
| `sh/multi_turn/composition/bird/origin/run_0-3.sh` | 批量运行 (GPU 0-3) |
| `sh/multi_turn/composition/bird/origin/run_all.sh` | 运行所有版本 |

### Python 入口

```bash
# 主入口
python src/self_evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset bird \
    --split dev \
    --output eval_tmp/inference/limit10/v3/qwen3-4b/origin/bird \
    --K 16 --final-K 16 --M-list "1,2,4" --T 4 \
    --method v3 \
    --limit 10
```

### 评估

```
bash sh/multi_turn/evaluate_grid_search.sh <BASE_DIR> <EVAL_DIR> <MODEL_TAG> <DATASET>
    │
    ├── python src/utils/parser/for_eval.py       (从 checkpoint 提取结果)
    │       └── 输入: checkpoints/iter_*.pkl
    │       └── 输出: {dataset}_T{1,2,3,4}_results.json
    │
    └── python src/single_turn/evaluation_bird.py    (或 evaluation_spider.py)
            └── 输入: {dataset}_T{T}_results.json
            └── 输出: grid_search_results.csv, *_summary.log
```

### 输出目录

```
eval_tmp/inference/{limit${N}|full}/{VERSION}/{MODEL}/{METHOD}/{DATASET}/
├── M1/
│   ├── checkpoints/
│   │   ├── iter_0.pkl
│   │   ├── iter_1.pkl
│   │   ├── iter_2.pkl
│   │   └── iter_3.pkl
│   ├── {dataset}_T1_results.json
│   ├── {dataset}_T2_results.json
│   ├── {dataset}_T3_results.json
│   ├── {dataset}_T4_results.json
│   └── {dataset}_self_evolve_results.json
├── M2/
│   └── ...
├── M4/
│   └── ...
└── grid_search_results.csv
```

### 测试命令

```bash
# 快速测试 (10 samples)
VERSION=v3 LIMIT=10 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# 完整测试
VERSION=v3 LIMIT=0 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```

---

## 2. Critic Data Generation

### 调用链

```
sh/multi_turn/critic-data/data-gen/{model}.sh
    │
    └── bash sh/multi_turn/critic-data/data-gen/critic_data_gen.sh
            │
            ├── Step 1: 提取候选
            │   └── python src/utils/parser/for_critic.py
            │           --checkpoint-dir eval_tmp/inference/.../synsql/
            │           --output data/critic-data/.../all_candidates.jsonl
            │           --num-shards N
            │
            └── Step 2: 过滤数据
                └── python src/sql_repair/detector/filter_critic_data.py
                        --input all_candidates.jsonl
                        --output critic_training.jsonl
                        --only-high-conf-wrong
```

### 前置步骤: 生成 Checkpoints (SynSQL 数据)

```bash
# qwen3-4b: 16 shards (每机器 8 shards)
bash sh/multi_turn/critic-data/synsql-debug/parallel/qwen3-4b-parallel-1.sh  # 机器1
bash sh/multi_turn/critic-data/synsql-debug/parallel/qwen3-4b-parallel-2.sh  # 机器2

# qwen3-30b: 8 shards (每机器 4 shards)
bash sh/multi_turn/critic-data/synsql-debug/parallel/qwen3-30b-parallel-1.sh
bash sh/multi_turn/critic-data/synsql-debug/parallel/qwen3-30b-parallel-2.sh
```

### Python 入口

```bash
# Step 1: 提取
export PYTHONPATH="$PWD/src:$PWD/src/self_evolve:$PYTHONPATH"
python src/utils/parser/for_critic.py \
    --checkpoint-dir eval_tmp/inference/full/v3/qwen3-4b/origin/synsql \
    --output data/critic-data/full/v3/synsql/origin/qwen3-4b/all_candidates.jsonl \
    --num-shards 16 \
    --workers 8

# Step 2: 过滤
python src/sql_repair/detector/filter_critic_data.py \
    --input data/critic-data/.../all_candidates.jsonl \
    --output data/critic-data/.../critic_training.jsonl \
    --only-high-conf-wrong \
    --deduplicate
```

### 输出目录

```
data/critic-data/{full|limit${N}}/{VERSION}/{DATASET}/{METHOD}/{MODEL}/
├── all_candidates.jsonl     # 所有候选 (从 checkpoint 提取)
└── critic_training.jsonl    # 筛选后 (高分但错误)
```

### 测试命令

```bash
# 数据生成 (需先完成 synsql-debug 推理)
MODEL=qwen3-4b bash sh/multi_turn/critic-data/data-gen/critic_data_gen.sh

# 跳过提取，只做过滤
SKIP_EXTRACT=1 MODEL=qwen3-4b bash sh/multi_turn/critic-data/data-gen/critic_data_gen.sh
```

---

## 3. Critic Training

### 3.1 STaR Training

```
sh/multi_turn/critic-train/star/{model}.sh
    │
    └── python src/sql_repair/detector/train_star.py
            --model models/qwen3-4b
            --data data/critic-data/.../critic_training.jsonl
            --output models/critic/qwen3-4b-star
            --num-rounds 3
            --lora-rank 64
```

**STaR 训练包含:**
1. Rationalization: 同模型生成正确的 reasoning
2. Rejection Sampling: 筛选正确的样本
3. SFT Training: 监督微调

### 3.2 RL Training (GRPO)

```
sh/multi_turn/critic-train/rl/{model}.sh
    │
    ├── Step 1: 数据转换为 parquet 格式
    │
    └── Step 2: veRL GRPO 训练
            python -m verl.trainer.main_ppo \
                algorithm.adv_estimator=grpo \
                custom_reward_function.path=src/rewards/multi_turn_critic.py \
                custom_reward_function.name=compute_score
```

### 3.3 Merge LoRA

```
sh/multi_turn/critic-train/merge_lora.sh {model}
    │
    └── python src/sql_repair/detector/merge_lora.py
            --base models/qwen3-4b
            --adapter models/critic/qwen3-4b
            --output models/critic/qwen3-4b-merged
```

### 调用链总图

```
critic_training.jsonl
    │
    ├─▶ STaR Training ─────────────────────────────────────────┐
    │       └── src/sql_repair/detector/train_star.py          │
    │               ├── generate rationalization               │
    │               ├── format_training_data.py                │
    │               └── LlamaFactory SFT                       │
    │                                                          │
    └─▶ RL Training (GRPO) ────────────────────────────────────┤
            └── verl.trainer.main_ppo                          │
                    └── src/rewards/multi_turn_critic.py       │
                                                               │
                                                               ▼
                                                    models/critic/{model}
                                                               │
                                                               ▼
                                        merge_lora.sh ─▶ models/critic/{model}-merged
```

### 测试命令

```bash
# STaR 训练
bash sh/multi_turn/critic-train/star/qwen3-4b.sh

# RL 训练
bash sh/multi_turn/critic-train/rl/qwen3-4b.sh

# 合并 LoRA
bash sh/multi_turn/critic-train/merge_lora.sh qwen3-4b
```

---

## 4. Hybrid Evaluation (双模型评估)

### 调用链

```
sh/multi_turn/hybrid/{dataset}/{method}/{config}.sh
    │
    └── python src/self_evolve/run_sql_self_evolve.py
            --model models/qwen3-4b             # Generator
            --critic-model models/qwen3-30b     # Critic (或训练后的 critic)
            --method v3
            ...
```

### Shell 脚本

| 脚本 | 配置 |
|------|------|
| `hybrid/bird/origin/4b-gen-30b-critic.sh` | 4B 生成 + 30B 评分 |
| `hybrid/bird/origin/30b-gen-4b-critic.sh` | 30B 生成 + 4B 评分 |

### 测试命令

```bash
# 4B generator + 30B critic
VERSION=v3 LIMIT=10 bash sh/multi_turn/hybrid/bird/origin/4b-gen-30b-critic.sh

# 使用训练后的 critic
python src/self_evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --critic-model models/critic/qwen3-30b-merged \
    --dataset bird --split dev \
    --output eval_tmp/inference/test \
    --method v3 --limit 10
```

---

## 5. Single-Turn Inference (单轮推理)

### 调用链

```
sh/single_turn/standard/{dataset}/{method}/{model}.sh
    │
    ├── source sh/single_turn/common_config.sh
    │       └── 设置 LIMIT, GPU_IDS, N, TEMPERATURE
    │       └── get_model_path() 获取模型路径
    │
    └── run_single_turn MODEL DATASET ALGO
            │
            └── python src/single_turn/run.py
                    │
                    ├── src/single_turn/inference_dp.py    (数据并行推理)
                    │
                    └── Evaluation:
                        ├── src/single_turn/evaluation_bird.py
                        └── src/single_turn/evaluation_spider.py
```

### Shell 脚本

| 脚本 | 说明 |
|------|------|
| `sh/single_turn/standard/bird/origin/qwen3-4b.sh` | 单模型 |
| `sh/single_turn/composition/run_bird.sh` | 批量运行所有模型 |

### Python 入口

```bash
python src/single_turn/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output eval_tmp/inference/single_turn/full/qwen3-4b/origin/bird \
    --gpu_ids "0,1" \
    --n 16 \
    --temperature 0.8
```

### 输出目录

```
eval_tmp/inference/single_turn/{limit${N}|full}/{MODEL}/{METHOD}/{DATASET}/
├── predictions.json
└── evaluation_results.json
```

### 测试命令

```bash
# 单模型
GPU_IDS=0,1 LIMIT=10 bash sh/single_turn/standard/bird/origin/qwen3-4b.sh

# 批量运行
LIMIT=10 bash sh/single_turn/composition/run_bird.sh
```

---

## Quick Test Commands

### 测试完整 Pipeline (最小化)

```bash
# 设置环境
export PYTHONPATH="$PWD/src:$PWD/src/self_evolve:$PYTHONPATH"
cd /path/to/SQL-R2

# ==========================================
# Step 1: Multi_Turn Inference (10 samples)
# ==========================================
VERSION=v3 LIMIT=10 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# 验证输出
ls eval_tmp/inference/limit10/v3/qwen3-4b/origin/bird/M*/

# ==========================================
# Step 2: Critic Data Generation (需要 synsql checkpoints)
# ==========================================
# 先检查 checkpoint 是否存在
ls eval_tmp/inference/full/v3/qwen3-4b/origin/synsql/shard_*/

# 如果存在，运行数据生成
MODEL=qwen3-4b bash sh/multi_turn/critic-data/data-gen/critic_data_gen.sh

# ==========================================
# Step 3: Critic Training (需要 GPU)
# ==========================================
# STaR 训练
bash sh/multi_turn/critic-train/star/qwen3-4b.sh

# 或 RL 训练
# bash sh/multi_turn/critic-train/rl/qwen3-4b.sh

# ==========================================
# Step 4: Merge LoRA (如果用了 LoRA)
# ==========================================
bash sh/multi_turn/critic-train/merge_lora.sh qwen3-4b

# ==========================================
# Step 5: Hybrid Evaluation
# ==========================================
VERSION=v3 LIMIT=10 bash sh/multi_turn/hybrid/bird/origin/4b-gen-30b-critic.sh

# ==========================================
# Step 6: Single-Turn Baseline
# ==========================================
GPU_IDS=0,1 LIMIT=10 bash sh/single_turn/standard/bird/origin/qwen3-4b.sh
```

---

## 核心 Python 模块引用

| 模块 | 路径 | 说明 |
|------|------|------|
| **Self-Evolve** | `src/self_evolve/run_sql_self_evolve.py` | 主入口 |
| V1 RSA | `src/self_evolve/variants/v1_rsa.py` | 随机采样 |
| V2 Exec | `src/self_evolve/variants/v2_exec.py` | 执行选择 |
| V3 Hybrid | `src/self_evolve/variants/v3_hybrid.py` | 混合方法 |
| **Prompts** | `src/prompt/` | 提示词模板 |
| **Evaluation** | `src/single_turn/evaluation_*.py` | 评估脚本 |
| **Parser** | `src/utils/parser/for_eval.py` | 结果提取 |
| **Parser** | `src/utils/parser/for_critic.py` | Critic 数据提取 |
| **Critic Filter** | `src/sql_repair/detector/filter_critic_data.py` | 数据过滤 |
| **STaR Train** | `src/sql_repair/detector/train_star.py` | STaR 训练 |
| **Merge LoRA** | `src/sql_repair/detector/merge_lora.py` | 合并适配器 |
| **Rewards** | `src/rewards/multi_turn_critic.py` | RL 奖励函数 |
| **Single-Turn** | `src/single_turn/run.py` | 单轮推理 |

---

## 环境变量参考

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `VERSION` | Multi-turn 方法版本 | `v3` |
| `LIMIT` | 样本限制 (0=全量) | `100` (multi_turn), `0` (single_turn) |
| `GPU_IDS` | GPU ID 列表 | `0,1` |
| `DELAY` | 延迟启动秒数 | `0` |
| `N` | One-turn 采样数 | `16` |
| `TEMPERATURE` | 生成温度 | `0.8` |
| `PYTHONPATH` | Python 路径 | 需设置 `$PWD/src:$PWD/src/self_evolve` |

---

## 常见问题排查

### 1. ImportError / ModuleNotFoundError

```bash
# 确保设置 PYTHONPATH
export PYTHONPATH="$PWD/src:$PWD/src/self_evolve:$PYTHONPATH"
```

### 2. Checkpoint 不存在

```bash
# 检查 checkpoint 路径
ls eval_tmp/inference/*/v3/*/origin/*/checkpoints/

# 重新运行推理
VERSION=v3 LIMIT=10 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```

### 3. 评估脚本找不到

```bash
# 评估脚本在 src/single_turn/ 目录
python src/single_turn/evaluation_bird.py --help
python src/single_turn/evaluation_spider.py --help
```

### 4. Model 路径错误

```bash
# 检查模型符号链接
ls -la models/

# 常用模型路径
# models/qwen3-4b -> ../../model/Qwen3-4B
# models/qwen3-30b -> ../../model/Qwen3-30B-A3B
```
