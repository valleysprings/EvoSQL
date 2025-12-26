# Claude Code Guide for TTS²

This document provides guidance for Claude Code when working on the TTS² (Test-Time Scaling Text2SQL) project.

## Project Overview

TTS² is a test-time scaling framework for Text2SQL generation. It iteratively improves SQL query quality through self-evolution strategies, combining RL-trained models with multi-round refinement.

## Key Directories

```
src/                          # Main source directory
├── run.py                    # Main entry point for self-evolve
├── multi_turn/               # Core multi-turn evolution framework
│   ├── base/                 # Base classes
│   │   ├── base_evolve.py    # BaseSelfEvolve class, checkpoint utils
│   │   └── candidate_pool.py # CandidatePool for managing SQL candidates
│   ├── variants/             # Evolution method implementations
│   │   ├── iteration_evolve.py  # Iteration (Markovian) method
│   │   └── lineage_evolve.py    # Lineage (Critic-guided) method
│   ├── prompt/               # Prompt templates
│   │   ├── iteration_prompts.py # Prompts for iteration method
│   │   ├── lineage_prompts.py   # Prompts for lineage method
│   │   └── system_prompts.py    # System prompts
│   ├── rewards/              # Reward functions
│   │   ├── single_turn.py    # SQL execution reward (compute_score)
│   │   └── multi_turn_critic.py # Critic reward for RL
│   ├── trainer/              # Training modules
│   │   ├── detector/         # SQL error detection training
│   │   └── repairer/         # SQL repair training
│   └── config/               # vLLM and model configuration
├── single_turn/              # One-turn inference
│   ├── run.py                # One-pass SQL generation
│   └── inference_dp.py       # Data-parallel inference
└── utils/                    # Shared utilities
    ├── eval/                 # Evaluation
    │   ├── sql_execution.py  # SQL execution engine
    │   ├── evaluation_bird.py   # BIRD evaluation
    │   ├── evaluation_spider.py # Spider evaluation
    │   └── analysis.py       # Result analysis
    ├── parser/               # Parsing utilities
    │   ├── sql.py            # SQL parsing
    │   ├── llm.py            # LLM output parsing
    │   ├── for_critic.py     # Critic output parsing
    │   └── for_eval.py       # Evaluation output parsing
    ├── preprocess/           # Data preprocessing
    │   ├── dataloader.py     # Dataset loaders (load_spider, load_bird, load_synsql)
    │   └── input_seq.py      # Input sequence formatting
    └── logger/               # Logging utilities

sh/                           # Shell scripts
├── multi_turn/               # Test-time scaling scripts
│   ├── common_config.sh      # Shared configuration
│   ├── standard/             # Standard experiments
│   │   ├── bird/             # BIRD dataset
│   │   │   ├── origin/       # Base models
│   │   │   ├── dapo/         # DAPO trained
│   │   │   ├── drgrpo/       # DRGRPO trained
│   │   │   └── grpo/         # GRPO trained
│   │   ├── spider-dev/       # Spider dev set
│   │   └── spider-test/      # Spider test set
│   ├── composition/          # Multi-model composition
│   ├── critic-data/          # Critic training data generation
│   ├── critic-train/         # Critic training scripts
│   │   ├── star/             # STaR training
│   │   └── rl/               # RL training (GRPO)
│   └── evaluate_grid_search.sh # Grid search evaluation
└── single_turn/              # One-turn scripts
    ├── composition/          # Batch inference
    └── train/                # RL training (veRL)
```

## Running Experiments

### Environment Setup
```bash
export PYTHONPATH="$PWD/src:$PWD/src/multi_turn:$PYTHONPATH"
```

### Test-Time Scaling (Main)
```bash
# Lineage method (recommended)
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method lineage \
    --K 16 --M 4 --T 4

# Iteration method
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method iteration \
    --K 16 --M 4 --T 4

# Quick test with limit
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method lineage \
    --K 8 --M 2 --T 2 \
    --limit 10
```

### Using Shell Scripts
```bash
# Standard experiment (lineage)
VERSION=lineage bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# Iteration method
VERSION=iteration bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# With sample limit
VERSION=lineage LIMIT=100 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```

## Key Files Reference

| File | Purpose |
|------|---------|
| `src/run.py` | Main entry point for self-evolve |
| `src/multi_turn/variants/lineage_evolve.py` | Lineage (recommended) implementation |
| `src/multi_turn/variants/iteration_evolve.py` | Iteration implementation |
| `src/multi_turn/prompt/lineage_prompts.py` | Lineage prompt templates |
| `src/multi_turn/prompt/iteration_prompts.py` | Iteration prompt templates |
| `src/multi_turn/base/base_evolve.py` | BaseSelfEvolve class and checkpoint utilities |
| `src/multi_turn/base/candidate_pool.py` | CandidatePool for SQL candidate management |
| `src/multi_turn/rewards/single_turn.py` | SQL execution reward (compute_score) |
| `src/utils/eval/sql_execution.py` | SQL execution engine |
| `src/utils/preprocess/dataloader.py` | Dataset loaders |
| `sh/multi_turn/common_config.sh` | Shared shell script configuration |

## Self-Evolution Methods

### Iteration (Markovian Aggregation)
- Per-round aggregation based on M best candidates
- Selection based on SQL execution results or random
- Two prompt styles: `exec` (with execution info) or `rsa` (without)
- File: `src/multi_turn/variants/iteration_evolve.py`

### Lineage (Critic-guided Evolution) - Recommended
- LLM Verifier for 4-dimensional scoring (syntax, schema, logic, completeness)
- Targeted mutation with specific clause fixing
- Consistency routing to skip easy problems
- File: `src/multi_turn/variants/lineage_evolve.py`

## Common Tasks

### Adding a New Evolution Method
1. Create new file in `src/multi_turn/variants/`
2. Inherit from `BaseSelfEvolve` in `src/multi_turn/base/base_evolve.py`
3. Implement `run_iteration()` method
4. Register in `src/run.py`

### Modifying Prompts
- Iteration prompts: `src/multi_turn/prompt/iteration_prompts.py`
- Lineage prompts: `src/multi_turn/prompt/lineage_prompts.py`

### Adding Evaluation Metrics
- SQL execution: `src/utils/eval/sql_execution.py`
- One-turn reward: `src/multi_turn/rewards/single_turn.py`
- Multi-turn critic reward: `src/multi_turn/rewards/multi_turn_critic.py`

## Datasets

- **Spider**: `data/Spider/` (dev.json, test_database/)
- **BIRD**: `data/BIRD/` (dev.json, database/)

Database paths:
- Spider: `data/Spider/test_database/{db_id}/{db_id}.sqlite`
- BIRD: `data/BIRD/database/{db_id}/{db_id}.sqlite`

## Output Structure

```
eval_tmp/inference/{version}/{model}/{method}/{dataset}/
├── M1/                    # Results for M=1
│   ├── checkpoints/       # Iteration checkpoints
│   └── {dataset}_self_evolve_results.json
├── M2/
└── M4/
```

## Debugging

### Check iteration progress
```python
import pickle
data = pickle.load(open('results/checkpoints/iter_0.pkl', 'rb'))
print(data[0].keys())
```

### Run with debug logging
```bash
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/debug \
    --method lineage \
    --debug \
    --limit 10
```

## Notes

- Models are accessed via symlink: `models/ -> ../../model/`
- Use `--M-list "1,2,4"` to run multiple M values with single model load
- Checkpoints are saved after each iteration for resume capability
- Use `--resume` flag to continue from last checkpoint
