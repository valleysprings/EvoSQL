# Multi-Turn SQL Evolution

改进的自我演化策略，用于 NL2SQL 任务。

---

## 版本选择指南 (Version Selector)

### 快速选择

| 场景 | 推荐方法 | 命令 |
|------|----------|------|
| **Production/最佳效果** | **Lineage** | `--method lineage` |
| **调试/对比** | Iteration | `--method iteration` |
| **无执行信息** | Iteration-noexec | `--method iteration --prompt-style rsa` |

### 方法对比

| Feature | Iteration | Lineage |
|---------|-----------|---------|
| **Context** | All candidates per iteration | Full lineage history |
| **Selection** | Greedy (heuristics) or pass/maj@K | LLM Confidence Score |
| **Scoring** | SQL Execution | LLM Verifier (4 dims) |
| **Mutation** | Per-round aggregation | Targeted mutation |
| **Consistency Routing** | Yes (skip easy problems) | Yes (skip easy problems) |
| **Speed** | Fast | Medium |

---

## 文件结构

```
src/
├── run.py                     # 主入口
│                              #   - --method iteration/lineage
│                              #   - 支持 Spider/BIRD 数据集
│
├── multi_turn/
│   ├── base/
│   │   └── base_evolve.py     # 基类 BaseSelfEvolve
│   │                          #   - 共享的初始化、checkpoint、导出逻辑
│   │
│   ├── variants/
│   │   ├── iteration_evolve.py # Iteration 方法
│   │   │                       #   - Markovian per-round aggregation
│   │   │                       #   - 支持 exec/rsa prompt styles
│   │   │
│   │   └── lineage_evolve.py   # Lineage 方法 (推荐)
│   │                           #   - LLM Verifier scoring
│   │                           #   - Targeted mutation
│   │                           #   - Consistency routing
│   │
│   ├── prompt/
│   │   ├── iteration_prompts.py    # Iteration prompt templates
│   │   └── lineage_prompts.py      # Lineage prompt templates
│   │
│   ├── config/                # LLM 配置
│   ├── rewards/               # 奖励函数
│   └── trainer/               # Detector/Repairer 训练
│
├── single_turn/               # 单轮推理
└── utils/                     # 工具函数
```

---

## 使用示例

### Lineage (推荐)

```bash
# 完整配置
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/lineage_test \
    --method lineage \
    --K 16 --M 4 --T 4

# 强制进化 (即使 LLM 判断 NONE)
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/lineage_force \
    --method lineage \
    --K 16 --M 4 --T 4 \
    --force-evolve

# 过采样模式 (当有效候选不足时)
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/lineage_overgen \
    --method lineage \
    --K 16 --M 4 --T 4 \
    --rollout-multiplier 2
```

### Iteration

```bash
# 带执行信息
python src/run.py \
    --model models/qwen3-4b \
    --dataset spider-dev \
    --output results/iteration_test \
    --method iteration \
    --prompt-style exec \
    --K 16 --M 4 --T 4

# 不带执行信息
python src/run.py \
    --model models/qwen3-4b \
    --dataset spider-dev \
    --output results/iteration_noexec \
    --method iteration \
    --prompt-style rsa \
    --K 16 --M 4 --T 4
```

---

## 参数说明

### 通用参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--method` | 方法选择: iteration/lineage | lineage |
| `--model` | 模型路径 | (必需) |
| `--dataset` | 数据集: spider-dev/spider-test/bird | spider-dev |
| `--output` | 输出目录 | (必需) |
| `--K` | 每次迭代生成数量 | 8 |
| `--M` | 聚合采样数量 | 4 |
| `--T` | 总迭代次数 | 5 |
| `--temperature` | 采样温度 | 1.0 |
| `--seed` | 随机种子 | 1234 |

### Iteration 专属参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--prompt-style` | prompt 风格: exec/rsa | exec |

### Lineage 专属参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--use-verifier` | 使用 LLM verifier | True |
| `--no-verifier` | 禁用 LLM verifier | False |
| `--consistency-threshold` | 一致性阈值 | None |
| `--no-skip-consistent` | 不跳过一致问题 | False |
| `--force-evolve` | 强制进化 | False |
| `--rollout-multiplier` | 过采样倍数 | 1 |
| `--first-round-temperature` | 首轮温度 | 同 --temperature |

---

## Shell 脚本使用

### VERSION 选项

| VERSION | 方法 | 说明 |
|---------|------|------|
| `iteration` | Iteration | 带执行信息的 aggregation |
| `iteration-noexec` | Iteration | 不带执行信息 (RSA 风格) |
| `lineage` | Lineage | 默认 lineage 配置 |
| `lineage-overgen` | Lineage | 过采样模式 |
| `lineage-force` | Lineage | 强制进化 |
| `lineage-force-overgen` | Lineage | 强制进化 + 过采样 |

### 使用示例

```bash
# 使用 lineage 方法
VERSION=lineage bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# 使用 iteration 方法
VERSION=iteration bash sh/multi_turn/standard/spider-dev/origin/qwen7b.sh

# 带 limit 的快速测试
VERSION=lineage LIMIT=100 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```