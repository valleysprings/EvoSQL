# TTS² Development Plan (Revised)

**Focus**: 实验改进 > 复现 baseline
**Priority**: 1. 数据集扩展 2. Critic/Gen 训练 3. Prompt/Context 优化

---

## Priority 1: 数据集扩展 (HIGH)

### 目标
扩展到更多数据集，增强泛化性和论文说服力

### 任务
- [ ] **SynSQL** 集成
  - 已有 dataloader 支持 (`load_synsql`)
  - 验证数据格式兼容性
  - 运行 baseline 实验

- [ ] **WikiSQL** (可选)
  - 简单数据集，用于展示 scaling 效果
  - 需要添加 dataloader

- [ ] **KaggleDBQA** (可选)
  - 真实世界数据集
  - 复杂度介于 Spider 和 BIRD 之间

### 实现步骤
1. 在 `src/utils/preprocess/dataloader.py` 添加新数据集 loader
2. 在 `src/utils/eval/` 添加对应评估脚本
3. 在 `sh/multi_turn/standard/` 添加实验脚本

---

## Priority 2: Critic/Gen 训练 (HIGH)

### 目标
训练更好的 Critic 模型，提升 mutation target 识别准确率

### Critic 训练流程
```
数据生成 → STaR 训练 → RL 训练 (GRPO)
```

### 任务
- [ ] **数据生成**
  - `sh/multi_turn/critic-data/raw/generate.sh`
  - 从 self-evolve 过程中收集 (question, sql, target) 三元组
  - 确保正负样本平衡

- [ ] **STaR 训练**
  - `sh/multi_turn/critic-train/star/`
  - 使用 LlamaFactory 进行 SFT
  - 验证 loss 收敛

- [ ] **RL 训练 (可选)**
  - `sh/multi_turn/critic-train/rl/`
  - 使用 GRPO 进一步优化
  - 需要定义好 reward function

### 关键文件
- `src/multi_turn/trainer/detector/data_gen/` - 数据生成
- `src/multi_turn/trainer/detector/training/` - 训练脚本
- `src/multi_turn/op/critic_operator.py` - Critic 调用

---

## Priority 3: Prompt/Context 优化 (MEDIUM)

### 目标
优化 prompt 和 context management，提升模型效果

### 任务
- [ ] **Lineage Prompt 优化**
  - `src/multi_turn/prompt/lineage_prompts.py`
  - 改进 mutation target 描述
  - 优化 verifier scoring prompt

- [ ] **Context Management**
  - 控制 context 长度，避免超出模型限制
  - 优化历史信息的选择和压缩
  - 考虑 sliding window 策略

- [ ] **Schema Linking 改进**
  - `src/utils/preprocess/input_seq.py`
  - 更好的 schema 表示
  - 相关列/表的筛选

---

## Priority 4: Ablation 实验 (LOW)

### 任务
- [ ] **Scaling Analysis**
  - K scaling: K ∈ {4, 8, 16, 32}
  - M scaling: M ∈ {1, 2, 4}
  - T scaling: T ∈ {1, 2, 3, 4}

- [ ] **Component Ablation**
  - w/o LLM Verifier
  - w/o Target Mutation
  - w/o Early Stopping

---

## 关键结果表格

### Main Results
```
| Model      | Method    | Spider-dev | BIRD |
|------------|-----------|------------|------|
| Qwen3-4B   | Iteration | ?          | ?    |
| Qwen3-4B   | Lineage   | ?          | ?    |
| Qwen3-30B  | Lineage   | ?          | ?    |
```

### Ablation
```
| Variant              | Spider-dev | BIRD |
|----------------------|------------|------|
| Full (Lineage)       | ?          | ?    |
| - w/o LLM Verifier   | ?          | ?    |
| - w/o Target Mutation| ?          | ?    |
| - w/o Early Stopping | ?          | ?    |
```

---

## 风险应对

- **Baseline 复现困难**: 直接引用论文数据
- **效果不够 SOTA**: 强调 scaling 分析和效率
- **时间不够**: 优先完成 Priority 1-2

---

## 参考资源

### Papers
- Spider: Yu et al., 2018
- BIRD: Li et al., 2023
- STaR: Zelikman et al., 2022
- GRPO: Shao et al., 2024

### 相关工作 (引用数据即可)
- DIN-SQL, DAIL-SQL, MAC-SQL, Self-Refine, Self-Debug
