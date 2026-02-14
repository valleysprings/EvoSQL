# Claude Code Guide for TTS²

## Project Overview

TTS² (Test-Time Scaling Text2SQL) 通过自我演化策略在推理时迭代改进 SQL 生成质量。

## Key Directories

```
src/
├── run.py                    # 主入口
├── base/                     # 基础组件
│   ├── structures.py             # Candidate/Problem 数据结构
│   ├── early_stop.py             # 早停策略
│   ├── critic.py                 # Critic 算子 (评分+路由)
│   └── generator.py              # Generator 算子 (SQL生成)
├── memory/                   # 状态管理
│   ├── pool.py                   # ProblemState (候选池)
│   ├── score.py                  # 评分逻辑
│   ├── selection.py              # 选择策略
│   └── executor.py               # SQL 执行
├── variants/                 # 演化方法
│   ├── iteration_evolve.py       # Iteration 方法
│   └── lineage_evolve.py         # Lineage 方法 (推荐, 含 experience 模式)
├── prompt/                   # Prompt 模板
│   ├── system.py                 # System prompts
│   ├── generator.py              # Generator templates
│   ├── critic.py                 # Critic scoring templates
│   ├── router.py                 # Router templates (experience mode)
│   └── inference.py              # Inference instructions
├── config/                   # 配置
│   ├── llm_config.yaml
│   └── evolve_config.yaml
└── utils/
    ├── eval/                 # 评估
    │   ├── sql_execution.py      # SQL 执行引擎
    │   ├── evaluation_bird.py
    │   ├── evaluation_spider.py
    │   ├── grid_eval.py          # Grid search 评估
    │   ├── analysis.py           # 结果分析
    │   ├── method_comparison.py  # 方法对比
    │   ├── early_stop_analysis.py # 早停分析
    │   └── test_unit.py          # 单元测试
    ├── parser/               # 解析
    │   ├── llm.py                # LLM 输出解析
    │   └── args.py               # 参数解析
    ├── preprocess/           # 数据预处理
    │   ├── dataloader.py         # 数据加载
    │   └── input_seq.py          # 输入序列格式化
    └── logger/               # 日志
        ├── progress_logger.py
        ├── time_logger.py
        └── critic_logger.py

sh/
├── multi_turn/
│   ├── common_config.sh      # 共享配置
│   ├── standard/             # 标准实验 (bird/, spider-dev/, spider-test/)
│   ├── hybrid/               # 混合模型实验
│   ├── composition/          # 组合实验
│   ├── critic-data/          # Critic 数据生成
│   └── critic-train/         # Critic 训练 (star/, rl/)
└── single_turn/              # 单轮实验脚本
```

## Architecture

### Core Components

**Base Layer** (`src/base/`)
- `Candidate`: SQL 候选数据结构 (dataclass)
- `Problem`: 问题实例数据结构 (dataclass)
- `EarlyStopPolicy`: 三级早停策略

**Operators** (`src/base/`)
- `critic.py`: LLM-based 评分
  - `critic()`: 基础评分 (单候选)
  - `critic_prompt()`: 构建评分 prompt
- `generator.py`: SQL 生成
  - `build_elicit_prompt()`: 初始生成 (Round 0)
  - `build_aggregated_prompt()`: 聚合突变 (Round 1+)
  - `generate_auxiliary_sqls()`: 辅助 SQL 生成

**Memory Layer** (`src/memory/`)
- `Pool`: 候选池管理 (去重、评分、选择、导出)
- `router.py`: 路由算子 (pre-eval + decide, experience mode)
  - `critic_router()`: 统一路由
  - `critic_experience()`: 经验评分
- `score.py`: 评分计算 (temporal decay + consistency bonus)
- `selection.py`: 选择策略 (softmax sampling)
- `executor.py`: SQL 执行 (execute_to_pool)

### Design Principles

1. **Separation of Concerns**
   - Critic: 只做评分和路由，不执行 SQL
   - Generator: 只做 SQL 生成，不执行
   - Executor: 统一的 SQL 执行入口

2. **Dataclass-First**
   - 使用 `Candidate` 和 `Problem` dataclass
   - 类型安全，明确字段定义
   - 避免 dict-based 访问

3. **Unified Routing**
   - `critic_router()` 统一处理 pre-eval 和 decide
   - 通过 `iteration` 参数区分模式

## Quick Start

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"

# Lineage 方法 (推荐)
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method lineage \
    --K 16 --M 4 --T 4

# Lineage with experience mode
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method lineage \
    --use-experience \
    --K 16 --M 4 --T 4

# 快速测试
python src/run.py --model models/qwen3-4b --dataset bird \
    --output results/test --method lineage --limit 10
```

## Key Files

| File | Purpose |
|------|---------|
| `src/run.py` | 主入口 |
| `src/variants/lineage_evolve.py` | Lineage 实现 (含 experience 模式) |
| `src/base/critic.py` | Critic 算子 (评分+路由) |
| `src/base/generator.py` | Generator 算子 (SQL生成) |
| `src/memory/pool.py` | 候选池管理 |
| `src/memory/executor.py` | SQL 执行 |
| `src/base/early_stop.py` | 早停策略 |
| `src/prompt/critic.py` | Critic scoring templates |
| `src/prompt/router.py` | Router templates (experience mode) |
| `src/prompt/generator.py` | Generator templates |
| `src/utils/eval/sql_execution.py` | SQL 执行引擎 |
| `src/utils/preprocess/dataloader.py` | 数据加载 |

## Methods

### Lineage (推荐)
- LLM Verifier 4维评分 (syntax, schema, logic, completeness)
- 目标突变 (SELECT/JOIN/WHERE/GROUP)
- 一致性路由跳过简单问题
- `--use-experience` 启用 experience 模式:
  - Critic-guided 自适应生成
  - 经验累积 (auxiliary SQL)
  - 动态路由 (pre-eval + decide)

### Iteration
- 每轮 Markovian 聚合
- 支持 exec/rsa prompt 风格

## Common Tasks

### 修改 Prompts
- `src/prompt/critic.py` - Scoring templates
- `src/prompt/generator.py` - Generator templates
- `src/prompt/router.py` - Router templates (experience mode)

### 修改 Operators
- `src/base/critic.py` - 评分和路由逻辑
- `src/base/generator.py` - SQL 生成逻辑

### 训练 Critic
```bash
bash sh/multi_turn/critic-data/raw/generate.sh   # 生成数据
bash sh/multi_turn/critic-train/star/qwen3-4b.sh # STaR 训练
bash sh/multi_turn/critic-train/rl/qwen3-4b.sh   # RL 训练
```

## Datasets

- **Spider**: `data/Spider/` (dev.json, test_database/)
- **BIRD**: `data/BIRD/` (dev.json, database/)

## Notes

- Models symlink: `models/ -> ../../model/`
- `--M-list "1,2,4"` 单次加载运行多个 M 值
- `--resume` 从 checkpoint 恢复

