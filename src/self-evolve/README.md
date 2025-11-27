# Self-Evolve for SQL

改进的自我演化策略，用于 NL2SQL 任务。

---

## 版本选择指南 (Version Selector)

### 快速选择

| 场景 | 推荐方法 | 命令 |
|------|----------|------|
| **快速实验/Baseline** | RSA | `--method rsa` |
| **Production/最佳效果** | **V3** | `--method v3` |
| **调试/对比** | V2 | `--method v2` |
| **研究 skeleton** | Skeleton | `--method skeleton` |

### 方法对比

```
┌────────────────────────────────────────────────────────────────────────────┐
│                           METHOD COMPARISON                                 │
├────────────┬───────────────┬───────────────┬───────────────┬───────────────┤
│   Feature  │      RSA      │      V2       │   Skeleton    │     V3        │
│            │   (Original)  │ (Exec-based)  │  (Mutation)   │ (Recommended) │
├────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
│ Elicit vs  │   Same        │   Different   │   Different   │   Different   │
│ Aggregate  │   Prompt      │   Prompts     │   Prompts     │   Prompts     │
├────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
│ Skeleton   │      No       │      No       │   Yes (LLM)   │ Yes (Consensus│
│ Extraction │               │               │               │   + Simple)   │
├────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
│ Selection  │   Random      │   Exec-based  │  Confidence   │  Confidence   │
│ Strategy   │   Sample      │   (has_result)│    Score      │    Score      │
├────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
│ Mutation   │      No       │      No       │   Random      │   Controlled  │
│ Target     │               │               │   Target      │   (Rotate)    │
├────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
│ Verifier   │      No       │   SQL Exec    │ LLM Confidence│ LLM Confidence│
├────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
│ Router     │      No       │      No       │      No       │   Yes         │
│ (Skip Easy)│               │               │               │ (Consistency) │
├────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
│ Speed      │   Fast        │   Fast        │   Slow        │   Medium      │
├────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
│ Quality    │   Low         │   Medium      │   Medium      │   High        │
└────────────┴───────────────┴───────────────┴───────────────┴───────────────┘
```

---

## 文件结构和特点

```
src/self-evolve/
├── run_sql_self_evolve.py        # 主入口 - SQL 任务适配器
│                                 #   - 支持 --method 选择版本
│                                 #   - 支持 Spider/BIRD 数据集
│                                 #   - 自动评估管道
│
├── self_aggregation.py           # V2 - Execution-based Selection
│                                 #   - build_prompt_v2: 区分 elicit/aggregation
│                                 #   - self_evolve_iteration_v2: 执行验证选择
│                                 #   - 问题: 需要显式导入 v2 函数
│
├── self_aggregation_rsa.py       # RSA - Random Sample Aggregation (Original)
│                                 #   - aggregate_prompt: 通用聚合 prompt
│                                 #   - uniform_sample: 随机采样
│                                 #   - 最简单，作为 baseline
│
├── self_aggregation_skeleton.py  # Skeleton - 基于骨架的变异
│                                 #   - extract_skeleton_simple/with_llm
│                                 #   - build_mutation_prompt
│                                 #   - score_candidates_with_llm
│                                 #   - 问题: 随机选择 base 和 target
│
├── self_aggregation_v3.py        # V3 - Skeleton-Constrained with Verifier
│                                 #   - check_consistency: 一致性检测/路由
│                                 #   - run_round_0_elicit: 分解式生成
│                                 #   - run_mutation_round: 控制式变异
│                                 #   - 推荐用于生产环境
│
└── prompt/                       # Prompt 模板
    ├── evolve.py                 #   - build_elicit_prompt
    │                             #   - build_aggregation_prompt
    │                             #   - SQL_ELICIT_INSTRUCTIONS
    │                             #   - SQL_AGGREGATION_INSTRUCTIONS
    │
    └── skeleton_mutation.py      #   - SKELETON_EXTRACT_PROMPT
                                  #   - SQL_MUTATION_TEMPLATE
                                  #   - SQL_CONFIDENCE_PROMPT
                                  #   - MUTATION_TARGETS
```

---

## 方法详解

### RSA (self_aggregation_rsa.py)

```
Round 0: question → K candidates
Round 1+: question + random_sample(M, candidates) → K candidates
Final: majority_voting(all_candidates)
```

**特点**:
- 最简单的实现
- 第一轮和后续轮用相同的 aggregation prompt
- 随机采样 M 个 candidates 作为参考
- 适合作为 baseline 对比

**何时使用**: 快速实验、baseline 对比

### V2 (self_aggregation.py → self_evolve_iteration_v2)

```
Round 0: elicit_prompt(question) → K candidates
         执行 SQL 检查 syntax/result
Round 1+: aggregation_prompt(question, exec_info) → K candidates
          选择基于执行结果 (has_result > syntax_valid)
```

**特点**:
- 区分 elicit (第一轮) 和 aggregation (后续轮) prompt
- 基于 SQL 执行结果选择 candidates
- 无需 LLM verifier，速度快

**何时使用**: 需要 exec-based selection 但不需要 verifier

**注意**: `run_sql_self_evolve.py` 默认导入的是旧版 `self_evolve_iteration`，
需要显式改用 `self_evolve_iteration_v2`

### Skeleton (self_aggregation_skeleton.py)

```
Round 0: elicit_prompt(question) → K candidates
         提取 skeleton (从 best candidate)
Round 1+: mutation_prompt(question, skeleton, random_base, random_target) → K
          LLM confidence scoring
          选择 top M by confidence
```

**特点**:
- 从第一轮提取 SQL skeleton (结构模板)
- 后续轮基于 skeleton 进行 mutation
- 使用 LLM 进行 confidence scoring

**问题**:
- 随机选择 base candidate 和 mutation target
- 可能丢失好的解

### V3 (self_aggregation_v3.py) - 推荐

```
Round 0: elicit_with_decomposition(question) → K candidates
         提取 skeleton (从 majority consensus)
         检测一致性 → 路由决策

Router:  if consistent → skip mutation, 直接 majority voting
         else → 进入 mutation 循环

Round 1+: mutation_prompt(question, skeleton, BEST_base, CONTROLLED_target)
          每个 candidate 修改不同部分 (SELECT/JOIN/WHERE/GROUP)
          Verifier 打分 (1-10)
          选择 top M by confidence

Final: majority_voting(final_candidates)
```

**特点**:
- 分解式思考的 elicit prompt
- 从 majority consensus 提取 skeleton
- 一致性检测 → 简单任务跳过 mutation
- 选择 BEST candidate 作为 base (不是随机)
- 控制式 mutation (每个候选修改不同部分)
- LLM verifier 打分 (无 gold answer 泄露)

**何时使用**: Production, 追求最佳效果

---

## 使用示例

### RSA (Original)

```bash
python src/self-evolve/run_sql_self_evolve.py \
    --model checkpoints/your-model \
    --dataset spider \
    --output results/rsa_test \
    --method rsa \
    --K 16 --M 4 --T 4
```

### V2 (Execution-based)

```bash
python src/self-evolve/run_sql_self_evolve.py \
    --model checkpoints/your-model \
    --dataset spider \
    --output results/v2_test \
    --method v2 \
    --K 16 --M 4 --T 4
```

### Skeleton

```bash
python src/self-evolve/run_sql_self_evolve.py \
    --model checkpoints/your-model \
    --dataset spider \
    --output results/skeleton_test \
    --method skeleton \
    --K 16 --M 4 --T 4 \
    --use-llm-confidence
```

### V3 (Recommended)

```bash
# 完整配置
python src/self-evolve/run_sql_self_evolve.py \
    --model checkpoints/your-model \
    --dataset spider \
    --output results/v3_test \
    --method v3 \
    --K 16 --M 4 --T 4 \
    --consistency-threshold 0.6

# 快速版 (无 verifier)
python src/self-evolve/run_sql_self_evolve.py \
    --model checkpoints/your-model \
    --dataset spider \
    --output results/v3_fast \
    --method v3 \
    --K 16 --M 4 --T 4 \
    --no-verifier

# 强制所有问题跑 mutation
python src/self-evolve/run_sql_self_evolve.py \
    --model checkpoints/your-model \
    --dataset spider \
    --output results/v3_full \
    --method v3 \
    --K 16 --M 4 --T 4 \
    --no-skip-consistent
```

---

## 参数说明

### 通用参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--method` | 方法选择: rsa/v2/skeleton/v3 | v3 |
| `--model` | 模型路径 | (必需) |
| `--dataset` | 数据集: spider/bird | spider |
| `--output` | 输出目录 | (必需) |
| `--K` | 每次迭代生成数量 | 8 |
| `--M` | 聚合采样数量 | 4 |
| `--T` | 总迭代次数 | 5 |
| `--temperature` | 采样温度 | 1.0 |
| `--seed` | 随机种子 | 42 |

### V3 专属参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--consistency-threshold` | 一致性阈值 (0-1) | 0.6 |
| `--no-verifier` | 禁用 LLM verifier | False |
| `--no-skip-consistent` | 不跳过一致的问题 | False |

### Skeleton 专属参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--use-llm-skeleton` | 使用 LLM 提取 skeleton | False |
| `--use-llm-confidence` | 使用 LLM 打分 | True |

---

## 预期效果

根据你的 log 数据分析:

| 方法 | T=1 (baseline) | T=2 | T=3 | T=4 |
|------|----------------|-----|-----|-----|
| 原始 (旧 RSA) | 0.93 | 0.87 | 0.81 | 0.85 |
| V3 (预期) | 0.93 | 0.94+ | 0.95+ | 0.95+ |

V3 应该避免 mutation 导致的性能退化。

---

## 核心算法改进

### 1. 分解式 Elicit Prompt

```
原来: "Generate SQL for: {question}"
V3:   "1. Decompose the question into steps
       2. Identify tables and relationships
       3. Write SQL following the structure"
```

### 2. 一致性检测和路由

```python
is_consistent, majority_skeleton, stats = check_consistency(candidates)
if is_consistent:
    # 简单问题: 直接 majority voting
    return majority_voting(candidates)
else:
    # 复杂问题: 进入 mutation 循环
    continue_mutation()
```

### 3. 控制式 Mutation

```python
# 原来: random.choice(mutation_targets)
# V3: 每个 candidate 修改不同部分
for i in range(K):
    target = ["SELECT", "FROM_JOIN", "WHERE", "GROUP_ORDER"][i % 4]
    generate_mutation(base_sql, target)
```

### 4. LLM Verifier

```python
scores = verifier.evaluate(sql, question)
# scores = {syntax: 8, schema: 9, logic: 7, completeness: 8, confidence: 8}
# 无 gold answer 泄露
```

---

## FAQ

### Q: V3 为什么比 RSA 慢?
A: V3 需要额外的 verifier 调用。可以用 `--no-verifier` 禁用。

### Q: 什么是 consistency threshold?
A: 当 >= threshold 的 candidates 有相同的 skeleton/结果时，认为问题是"简单"的，
可以跳过 mutation 直接用 majority voting。

### Q: 如何选择 K, M, T?
- **K**: 越大越好，但更慢。推荐 16
- **M**: 聚合参考数量。推荐 4
- **T**: 迭代次数。V3 中通常 2-3 轮就够了 (一致问题会提前退出)

### Q: 如何调试?
```bash
# 使用 --limit 快速测试
python src/self-evolve/run_sql_self_evolve.py \
    --model your-model \
    --output results/debug \
    --method v3 \
    --limit 10

# 查看 checkpoint
python -c "
import pickle
data = pickle.load(open('results/debug/checkpoints/iter_0.pkl', 'rb'))
print(data[0]['skeleton'])
print(data[0]['consistency_stats'])
"
```

---

## 已知问题和 TODO

1. [FIXED] `run_sql_self_evolve.py` 的 v2 方法实际调用的是旧版函数
2. [FIXED] 随机选择 base candidate 导致好解丢失
3. [TODO] 添加 code repair 阶段 (语法修复)
4. [TODO] 支持更细粒度的 skeleton 提取
5. [TODO] 支持 multi-agent 协作
