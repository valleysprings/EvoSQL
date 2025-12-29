# Claude Code Guide for TTS²

## Project Overview

TTS² (Test-Time Scaling Text2SQL) 通过自我演化策略在推理时迭代改进 SQL 生成质量。

## Key Directories

```
src/
├── run.py                    # 主入口
├── multi_turn/               # 核心多轮演化框架
│   ├── base/                 # 基础组件
│   │   ├── base_evolve.py        # BaseSelfEvolve 基类
│   │   ├── candidate_pool.py     # SQL 候选管理
│   │   ├── candidate_score.py    # 评分逻辑
│   │   ├── candidate_selection.py # 选择策略
│   │   ├── candidate_executor.py  # SQL 执行
│   │   └── early_stop.py         # 早停策略
│   ├── op/                   # 算子
│   │   ├── critic_operator.py    # Critic 调用
│   │   └── generator_operator.py # Generator 调用
│   ├── variants/             # 演化方法
│   │   ├── iteration_evolve.py   # Iteration 方法
│   │   └── lineage_evolve.py     # Lineage 方法 (推荐)
│   ├── prompt/               # Prompt 模板
│   ├── rewards/              # 奖励函数
│   ├── trainer/              # 训练模块
│   │   ├── detector/data_gen/    # Detector 数据生成
│   │   ├── detector/training/    # Detector 训练
│   │   └── repairer/             # Repairer 训练
│   └── config/               # 配置
└── utils/
    ├── eval/                 # 评估
    │   ├── sql_execution.py      # SQL 执行引擎
    │   ├── evaluation_bird.py
    │   ├── evaluation_spider.py
    │   └── grid_eval.py          # Grid search 评估
    ├── parser/               # 解析
    │   ├── llm.py                # LLM 输出解析
    │   └── args.py               # 参数解析
    ├── preprocess/           # 数据预处理
    │   ├── dataloader.py         # 数据加载
    │   └── input_seq.py          # 输入序列格式化
    ├── logger/               # 日志
    │   ├── progress_logger.py
    │   ├── time_logger.py
    │   └── critic_logger.py
    └── debug/                # 调试工具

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

## Quick Start

```bash
export PYTHONPATH="$PWD/src:$PWD/src/multi_turn:$PYTHONPATH"

# Lineage 方法 (推荐)
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method lineage \
    --K 16 --M 4 --T 4

# 快速测试
python src/run.py --model models/qwen3-4b --dataset bird \
    --output results/test --method lineage --limit 10
```

## Key Files

| File | Purpose |
|------|---------|
| `src/run.py` | 主入口 |
| `src/multi_turn/variants/lineage_evolve.py` | Lineage 实现 |
| `src/multi_turn/base/candidate_pool.py` | 候选管理 |
| `src/multi_turn/base/early_stop.py` | 早停策略 |
| `src/multi_turn/op/critic_operator.py` | Critic 算子 |
| `src/multi_turn/prompt/lineage_prompts.py` | Lineage prompts |
| `src/utils/eval/sql_execution.py` | SQL 执行 |
| `src/utils/preprocess/dataloader.py` | 数据加载 |

## Methods

### Lineage (推荐)
- LLM Verifier 4维评分 (syntax, schema, logic, completeness)
- 目标突变 (SELECT/JOIN/WHERE/GROUP)
- 一致性路由跳过简单问题

### Iteration
- 每轮 Markovian 聚合
- 支持 exec/rsa prompt 风格

## Common Tasks

### 修改 Prompts
- `src/multi_turn/prompt/lineage_prompts.py`
- `src/multi_turn/prompt/iteration_prompts.py`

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
