# Shell Scripts Organization

This directory contains all training and inference scripts for the SQL-R2 project.

## Directory Structure

```
sh/
├── multi_turn/                 # Multi-turn test-time scaling experiments
│   ├── common_config.sh        # Shared configuration (VERSION, LIMIT, methods)
│   ├── analyze.sh              # Analysis script for all T,M,K combinations
│   ├── evaluate_grid_search.sh # Common evaluation script
│   ├── standard/               # Standard inference scripts (single model)
│   │   ├── bird/               # BIRD dataset
│   │   │   ├── origin/         # Base models (qwen3-4b.sh, qwen3b.sh, ...)
│   │   │   ├── grpo/           # GRPO checkpoints
│   │   │   ├── drgrpo/         # DRGRPO checkpoints
│   │   │   └── dapo/           # DAPO checkpoints
│   │   ├── spider-dev/         # Spider Dev dataset (same structure)
│   │   └── spider-test/        # Spider Test dataset (same structure)
│   └── composition/            # Batch composition scripts (multiple models)
│       ├── bird/               # BIRD batch runners
│       │   ├── origin/         # run.sh, run_overgen.sh, run_force.sh, ...
│       │   ├── grpo/
│       │   ├── drgrpo/
│       │   └── dapo/
│       ├── spider/             # Spider batch runners (same structure)
│       └── group/              # Cross-dataset batch runners
│           ├── bird/
│           ├── spider-dev/
│           ├── spider-test/
│           └── run_all.sh
│
├── single_turn/                   # One-pass (single-turn) inference experiments
│   ├── common_config.sh        # Shared configuration (LIMIT, GPU_IDS)
│   ├── standard/               # Standard inference scripts
│   │   ├── bird/               # BIRD dataset
│   │   │   ├── origin/         # Base models (8 models)
│   │   │   ├── grpo/           # GRPO checkpoints
│   │   │   ├── drgrpo/         # DRGRPO checkpoints
│   │   │   └── dapo/           # DAPO checkpoints
│   │   ├── spider-dev/         # Spider Dev (same structure)
│   │   └── spider-test/        # Spider Test (same structure)
│   └── composition/            # Batch runners
│       ├── run_bird.sh         # Run all 20 models on BIRD
│       ├── run_spider_dev.sh   # Run all 20 models on Spider Dev
│       └── run_spider_test.sh  # Run all 20 models on Spider Test
│
├── training/                   # Training scripts
│   ├── merge_checkpoints.sh    # Utility for merging checkpoints
│   ├── qwen3B/                 # Qwen2.5-Coder-3B training
│   ├── qwen7B/                 # Qwen2.5-Coder-7B training
│   ├── qwen3_4b/               # Qwen3-4B training
│   └── qwen3_30b/              # Qwen3-30B training
│
└── README.md                   # This file
```

## Multi_Turn Test-Time Scaling

Multi-turn experiments use iterative self-evolution with configurable methods.

### Version Methods

Configure via `VERSION` environment variable:

| Version | Description |
|---------|-------------|
| `v1` | Random Sample Aggregation (baseline) |
| `v2` | Execution-based Selection |
| `v3` | Skeleton-based with LLM Verifier (recommended) |
| `v3-fast` | v3 without verifier |
| `v3-full` | v3 without skipping consistent samples |
| `v3-overgen` | v3 with over-generation (x4 rollouts) |
| `v3-force` | v3 with forced mutation |
| `v3-force-overgen` | v3 with forced mutation + over-generation |

### Running Multi_Turn Experiments

**Single model (standard):**
```bash
# Run single model with specific version
VERSION=v3 LIMIT=200 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# Full dataset
VERSION=v3 LIMIT=0 bash sh/multi_turn/standard/spider-dev/grpo/qwen7b.sh
```

**Multiple models (composition):**
```bash
# Run all origin models on BIRD with v3-overgen
LIMIT=200 bash sh/multi_turn/composition/bird/origin/run_overgen.sh

# Run all GRPO models on Spider
LIMIT=100 bash sh/multi_turn/composition/spider/grpo/run.sh

# Run all experiments across datasets
bash sh/multi_turn/composition/group/run_all.sh
```

### Analysis

```bash
# Analyze results for BIRD dataset (limit200)
bash sh/multi_turn/analyze.sh 200 bird

# Analyze full dataset results
bash sh/multi_turn/analyze.sh 0 spider-dev
```

### Output Directories

- Inference results: `eval_tmp/inference/{limit${N}|full}/{VERSION}/{model}/{method}/{dataset}/`
- Evaluation results: `eval_res/evolve/{limit${N}|full}/{VERSION}/{dataset}/{method}/`
- Logs: `logs/multi_turn/{limit${N}|full}/{VERSION}/{dataset}/{method}/`

## One-Pass Inference

Single-turn inference using data parallel mode.

### Running One-Pass Experiments

**Single model (standard):**
```bash
# Run single model with specific GPUs
GPU_IDS=0,1 LIMIT=200 bash sh/single_turn/standard/bird/origin/qwen3-4b.sh

# Full dataset with 4 GPUs
GPU_IDS=0,1,2,3 LIMIT=0 bash sh/single_turn/standard/spider-dev/grpo/qwen7b.sh
```

**Batch runners (composition):**
```bash
# Run all 20 models on BIRD (runs 4 models in parallel)
LIMIT=200 bash sh/single_turn/composition/run_bird.sh

# Run all models on Spider Dev
LIMIT=0 bash sh/single_turn/composition/run_spider_dev.sh
```

### Output Directories

- Results: `eval_tmp/inference/{limit${N}|full}/single_turn/{model}/{method}/{dataset}/`
- Logs: `logs/single_turn/{limit${N}|full}/{dataset}/{method}/`

## Training

### Available Training Scripts

Each model directory contains three training algorithms:

```bash
sh/training/qwen3B/
├── qwen3B_dapo_training.sh   # DAPO training
├── qwen3B_dr_training.sh     # DRGRPO training
└── qwen3B_rl_training.sh     # GRPO training
```

### Running Training

```bash
# Train Qwen3B with DAPO
bash sh/training/qwen3B/qwen3B_dapo_training.sh

# Train Qwen7B with DRGRPO
bash sh/training/qwen7B/qwen7B_dr_training.sh

# Train Qwen3-30B with GRPO
bash sh/training/qwen3_30b/qwen3_30b_rl_training.sh
```

### Merge Checkpoints

```bash
bash sh/training/merge_checkpoints.sh
```

## Models

### Trained Models (4 base models x 3 algorithms = 12)

| Model | GRPO | DRGRPO | DAPO |
|-------|------|--------|------|
| Qwen2.5-Coder-3B | checkpoints/qwen3b_grpo | checkpoints/qwen3b_drgrpo | checkpoints/qwen3b_dapo |
| Qwen2.5-Coder-7B | checkpoints/qwen7b_grpo | checkpoints/qwen7b_drgrpo | checkpoints/qwen7b_dapo |
| Qwen3-4B | checkpoints/qwen3-4b_grpo | checkpoints/qwen3-4b_drgrpo | checkpoints/qwen3-4b_dapo |
| Qwen3-30B | checkpoints/qwen3-30b_grpo | checkpoints/qwen3-30b_drgrpo | checkpoints/qwen3-30b_dapo |

### Base Models (8 origin models)

| Model | Path |
|-------|------|
| Qwen2.5-Coder-3B-Instruct | models/qwen3b |
| Qwen2.5-Coder-7B-Instruct | models/qwen7b |
| Qwen3-4B | models/qwen3-4b |
| Qwen3-30B | models/qwen3-30b |
| OmniSQL-7B | models/omni7b |
| SQL-3B | models/sql3b |
| SQL-7B | models/sql7b |
| GPT-OSS-20B | models/gptoss20b |

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `VERSION` | Multi-turn method version | `v3` |
| `LIMIT` | Sample limit (0 = full) | `100` (multi_turn), `0` (single_turn) |
| `GPU_IDS` | GPU IDs for single_turn | `0,1` |
| `DELAY` | Delay start in seconds | `0` |
| `VERBOSE` | Print config debug info | unset |

## Quick Reference

```bash
# Multi-turn: Single experiment
VERSION=v3 LIMIT=200 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# Multi-turn: Batch with over-generation
LIMIT=200 bash sh/multi_turn/composition/bird/origin/run_overgen.sh

# One-pass: Single experiment
GPU_IDS=0,1 LIMIT=200 bash sh/single_turn/standard/bird/origin/qwen3-4b.sh

# One-pass: Batch all models
LIMIT=200 bash sh/single_turn/composition/run_bird.sh

# Training
bash sh/training/qwen3B/qwen3B_dapo_training.sh

# Analysis
bash sh/multi_turn/analyze.sh 200 bird
```
