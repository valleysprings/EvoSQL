# Claude Code Guide for TTS²

This document provides guidance for Claude Code when working on the TTS² (Test-Time Scaling Text2SQL) project.

## Project Overview

TTS² is a test-time scaling framework for Text2SQL generation. It iteratively improves SQL query quality through self-evolution strategies, combining RL-trained models with multi-round refinement.

## Key Directories

```
src/self_evolve/          # Core framework - main entry: run_sql_self_evolve.py
src/self_evolve/variants/ # V1 (RSA), V2 (Exec), V3 (Hybrid) implementations
src/self_evolve/debug/    # Debug utilities (analysis.py)
src/sql_repair/           # Detector + Repairer for SQL error correction
src/prompt/               # Prompt templates (v1_rsa.py, v2_exec.py, v3_hybrid.py)
src/rewards/              # Reward functions (single_turn.py, multi_turn_critic.py)
src/single_turn/             # One-turn inference and evaluation
src/utils/                # Utilities (parser/, eval/, preprocess/)
sh/multi_turn/            # Shell scripts for test-time scaling experiments
```

## Running Experiments

### Environment Setup
```bash
export PYTHONPATH="$PWD/src:$PWD/src/self_evolve:$PYTHONPATH"
```

### Test-Time Scaling (Main)
```bash
# V3 method (recommended)
python src/self_evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method v3 \
    --K 16 --M 4 --T 4

# Quick test with limit
python src/self_evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method v3 \
    --K 8 --M 2 --T 2 \
    --limit 10
```

### Using Shell Scripts
```bash
# Standard experiment
VERSION=v3 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# With sample limit
VERSION=v3 LIMIT=100 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```

## Key Files Reference

| File | Purpose |
|------|---------|
| `src/self_evolve/run_sql_self_evolve.py` | Main entry point for self-evolve |
| `src/self_evolve/variants/v3_hybrid.py` | V3 Hybrid (recommended) implementation |
| `src/prompt/v3_hybrid.py` | V3 prompt templates |
| `src/rewards/single_turn.py` | One-turn SQL reward for veRL training |
| `src/utils/eval/sql_execution.py` | SQL execution and evaluation |
| `sh/multi_turn/common_config.sh` | Shared shell script configuration |

## Self-Evolution Methods

### V1 (RSA - Random Sample Aggregation)
- Baseline method
- Random sampling for aggregation
- File: `src/self_evolve/variants/v1_rsa.py`

### V2 (Execution-based)
- Selection based on SQL execution results
- Prioritizes candidates with valid execution
- File: `src/self_evolve/variants/v2_exec.py`

### V3 (Hybrid + LLM Verifier) - Recommended
- Two unified operators: Execute + ScoreAndTarget
- Aggregated mutation with target grouping
- LLM verifier for confidence scoring
- File: `src/self_evolve/variants/v3_hybrid.py`

## Common Tasks

### Adding a New Evolution Method
1. Create new file in `src/self_evolve/variants/`
2. Inherit from `BaseSelfEvolve` in `src/self_evolve/base/base_evolve.py`
3. Implement `run_iteration()` method
4. Register in `src/self_evolve/run_sql_self_evolve.py`

### Modifying Prompts
- V1 prompts: `src/prompt/v1_rsa.py`
- V2 prompts: `src/prompt/v2_exec.py`
- V3 prompts: `src/prompt/v3_hybrid.py`

### Adding Evaluation Metrics
- SQL execution: `src/utils/eval/exec_eval.py`
- One-turn reward: `src/rewards/single_turn.py`
- Multi-turn critic reward: `src/rewards/multi_turn_critic.py`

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
print(data[0].keys())  # ['prompt', 'candidates', 'skeleton', ...]
```

### Run with debug logging
```bash
python src/self_evolve/run_sql_self_evolve.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/debug \
    --method v3 \
    --debug \
    --limit 10
```

## Notes

- Models are accessed via symlink: `models/ -> ../../model/`
- Use `--M-list "1,2,4"` to run multiple M values with single model load
- Checkpoints are saved after each iteration for resume capability
- Use `--resume` flag to continue from last checkpoint
