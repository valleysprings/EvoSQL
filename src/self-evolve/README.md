# Self-Evolve with Self-Aggregation

改进的自我演化策略，用于代码生成任务。

## 核心改进

相比原始的 `eval_code.py`，本实现有以下改进：

### 1. 原始方法 (eval_code.py)

```
每次迭代:
  对每个问题:
    从 candidates 中采样 k 个候选
    重复 population 次 (每次独立采样)
    生成 population 个新候选
  用新的 population 个候选替换旧候选 (Markovian)
```

**限制**:
- 每次只生成 1 个候选/采样组合
- 需要多次采样才能得到多个候选
- 强制 Markovian（只保留最新一轮）

### 2. 新方法 (self-evolve)

```
每次迭代:
  对每个问题:
    从历史候选池中 uniform sample M 个
    利用 vLLM 的 n 参数一次性生成 K 个 rollout
    添加到候选历史池
  根据 context_window 管理历史池大小
```

**改进**:
- ✅ 使用 vLLM 的 `n` 参数一次性生成 K 个 rollout（更高效）
- ✅ Uniform sampling 保证采样多样性
- ✅ 可配置 context window（Markovian / 多步记忆 / 完整历史）
- ✅ 更符合 self-consistency 的思想但增加了演化机制

## 核心参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `K` | 每次迭代生成的 rollout 数量 | 8 |
| `M` | 从历史池中采样的候选数量 | 4 |
| `T` | 总迭代次数 | 5 |
| `context_window` | 上下文窗口大小 | 1 |

### Context Window 详解

- `context_window=1`: **Markovian** - 只保留最新一轮的 K 个候选
- `context_window=N` (N>1): **多步记忆** - 保留最近 N 轮的所有候选
- `context_window=-1`: **完整历史** - 保留所有历史候选

**示例**:
```
设 K=8, M=4, context_window=2

Iteration 0: 生成 8 个候选 → 池大小 = 8
Iteration 1: 从 8 个中 sample 4 个，生成 8 个新候选 → 池大小 = 16 (保留最近 2 轮)
Iteration 2: 从 16 个中 sample 4 个，生成 8 个新候选 → 池大小 = 16 (丢弃最早一轮)
```

## 使用方法

### 基本用法

```bash
python src/self-evolve/run_self_evolve.py \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --dataset lcb \
    --output results/self-evolve/qwen3-4b \
    --K 8 \
    --M 4 \
    --T 5 \
    --context-window 1 \
    --temperature 1.0 \
    --max-tokens 8192 \
    --tp-size 4 \
    --seed 1234
```

### 多 GPU 数据并行

```bash
# GPU 0
python src/self-evolve/run_self_evolve.py \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --dataset lcb \
    --output results/self-evolve/qwen3-4b-gpu0 \
    --gpu-id 0 \
    --num-gpus 4 \
    --K 8 --M 4 --T 5

# GPU 1
python src/self-evolve/run_self_evolve.py \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --dataset lcb \
    --output results/self-evolve/qwen3-4b-gpu1 \
    --gpu-id 1 \
    --num-gpus 4 \
    --K 8 --M 4 --T 5
```

### 恢复训练

```bash
python src/self-evolve/run_self_evolve.py \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --dataset lcb \
    --output results/self-evolve/qwen3-4b \
    --K 8 --M 4 --T 5 \
    --resume
```

## 完整参数说明

### 模型和数据集
- `--model`: HuggingFace 模型路径
- `--dataset`: 数据集选择 (lcb, mbpp, he)
- `--lcb-version`: LiveCodeBench 版本 (默认: v6)

### 输出
- `--output`: 输出目录

### Self-Evolve 超参数
- `--K`: 每次迭代生成的 rollout 数量 (默认: 8)
- `--M`: 从历史池采样的候选数量 (默认: 4)
- `--T`: 总迭代次数 (默认: 5)
- `--context-window`: 上下文窗口大小 (默认: 1)

### 生成参数
- `--temperature`: 采样温度 (默认: 1.0)
- `--max-tokens`: 最大生成 token 数 (默认: 8192)

### 模型参数
- `--tp-size`: Tensor Parallel 大小 (默认: 4)
- `--dtype`: 模型数据类型 (默认: bfloat16)
- `--seed`: 随机种子 (默认: 1234)

### 数据并行
- `--gpu-id`: GPU ID (用于数据并行)
- `--num-gpus`: GPU 总数 (用于数据并行)

### 其他
- `--resume`: 从 checkpoint 恢复

## 输出文件

```
output_dir/
├── checkpoints/
│   ├── iter_0.pkl
│   ├── iter_1.pkl
│   └── ...
└── metrics.jsonl
```

- `checkpoints/iter_*.pkl`: 每次迭代的 checkpoint（包含所有候选）
- `metrics.jsonl`: 每次迭代的评估指标

## 理论优势

### 相比 Self-Consistency

Self-Consistency: 生成 N 个独立答案，投票选择最频繁的答案
- ❌ 答案之间没有信息传递
- ❌ 需要大量样本才能覆盖解空间

Self-Evolve:
- ✅ 通过聚合机制传递信息
- ✅ 答案质量随迭代提升
- ✅ 可以用更少的总样本数达到更好效果

### 相比原始 Aggregation (eval_code.py)

原始 Aggregation:
- ⚠️ 每次只生成 1 个候选/采样组合
- ⚠️ 强制 Markovian

Self-Evolve:
- ✅ 一次生成 K 个 rollout（利用 vLLM 并行性）
- ✅ 可配置记忆长度
- ✅ Uniform sampling 保证多样性

## 实现细节

### 核心函数

1. `self_evolve_iteration()`: 单次迭代
   - 从历史池 uniform sample M 个候选
   - 使用 vLLM 的 `n=K` 生成 K 个 rollout
   - 更新候选历史池

2. `manage_context_window()`: 管理历史池
   - `context_window=1`: 只保留当前
   - `context_window>1`: 保留最近 N 轮
   - `context_window=-1`: 保留所有

3. `uniform_sample()`: Uniform 采样
   - 从候选池中均匀采样 M 个
   - 保证采样多样性

### 关键设计选择

1. **为什么用 vLLM 的 `n` 参数？**
   - 一次前向传播生成多个候选
   - 比多次独立生成更高效
   - 自动处理 beam search / sampling

2. **为什么用 uniform sampling？**
   - 避免重复采样相同候选
   - 保证候选池的多样性
   - 简单有效

3. **为什么可配置 context window？**
   - Markovian (context_window=1): 节省内存，快速收敛
   - 多步记忆: 平衡内存和性能
   - 完整历史: 最大化信息利用，但内存开销大

## 示例配置

### 快速实验 (Markovian)
```bash
--K 4 --M 2 --T 3 --context-window 1
```
- 快速迭代，低内存
- 适合快速验证想法

### 标准配置
```bash
--K 8 --M 4 --T 5 --context-window 1
```
- 平衡性能和效率
- 推荐用于大多数任务

### 高性能配置
```bash
--K 16 --M 8 --T 10 --context-window 2
```
- 更多候选，更多迭代
- 保留两轮历史
- 适合追求最优性能

### 完整历史配置
```bash
--K 8 --M 4 --T 5 --context-window -1
```
- 保留所有历史
- 最大化信息利用
- 内存开销大，适合小数据集

## 预期效果

根据理论分析，相比 self-consistency：

1. **更少的总样本数**
   - Self-Consistency: 需要 64-128 个样本
   - Self-Evolve: K=8, T=5, 总共只生成 40 个样本

2. **更高的准确率**
   - 通过迭代聚合，答案质量逐步提升
   - 预期每次迭代有 5-10% 的提升

3. **更好的效率**
   - 利用 vLLM 的并行生成
   - 候选之间共享信息

## 调试和监控

运行时会打印：
- 第一个 prompt 示例（iteration 0）
- 第一个 response 示例（iteration 0）
- 每次迭代的评估指标
- Checkpoint 保存信息

可以通过 `metrics.jsonl` 追踪每次迭代的性能变化。
