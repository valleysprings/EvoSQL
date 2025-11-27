# Test-Time Scaling Scripts

Grid search scripts for comprehensive test-time scaling experiments on SQL generation models.

## Quick Start

```bash
# From project root
cd /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2

# Quick test to verify setup
bash sh/test_time_scaling/quick_test.sh

# Run a single experiment
bash sh/test_time_scaling/standard/origin/grid_search_qwen3-4b.sh

# Run on specific GPU
CUDA_VISIBLE_DEVICES=1 bash sh/test_time_scaling/standard/origin/grid_search_qwen3-4b.sh
```

## Directory Structure

```
test_time_scaling/
├── standard/
│   ├── origin/    - Base models (4 scripts)
│   ├── dapo/      - DAPO-trained models (4 scripts)
│   ├── grpo/      - GRPO-trained models (4 scripts)
│   └── drgrpo/    - DR-GRPO-trained models (4 scripts)
├── generate_grid_search_scripts.sh  - Regenerate all scripts
├── quick_test.sh                    - Quick verification test
└── README.md                         - This file
```

## Models & Configurations

**16 Scripts Total** = 4 models × 4 training methods

| Model | Base Path | Size | TP |
|-------|-----------|------|-----|
| qwen3b | `models/Qwen2.5-Coder-3B-Instruct` | 3B | 1 |
| qwen3-4b | `models/qwen3-4b` | 4B | 1 |
| qwen7b | `models/Qwen2.5-Coder-7B-Instruct` | 7B | 1 |
| qwen3-30b | `models/qwen3-30b` (MoE) | 30B | 1 |

| Method | Checkpoint Path |
|--------|----------------|
| origin | `models/{model}` |
| dapo/grpo/drgrpo | `checkpoints/8GPU-{model}-{METHOD}-BASE/global_step_15_merged/` |

## Grid Search Parameters

Each script tests **36 configurations**:
- **T** (iterations): {1, 2, 3, 4}
- **M** (aggregation): {1, 2, 4}
- **K** (rollouts): {4, 8, 16}

**Strategy**: Run 3 experiments (M=1,2,4; T=4; K=16), extract T=1,2,3 from checkpoints.

## Common Commands

### Run Single Model
```bash
# Origin model
bash sh/test_time_scaling/standard/origin/grid_search_qwen3-4b.sh

# Trained model
bash sh/test_time_scaling/standard/dapo/grid_search_qwen3-4b_dapo_step15.sh
```

### Run All Methods for One Model
```bash
for method in origin dapo grpo drgrpo; do
    bash sh/test_time_scaling/standard/${method}/grid_search_qwen3-4b*.sh
done
```

### Run All Models for One Method
```bash
for model in qwen3b qwen3-4b qwen7b qwen3-30b; do
    bash sh/test_time_scaling/standard/origin/grid_search_${model}.sh
done
```

### Parallel Execution (Different GPUs)
```bash
CUDA_VISIBLE_DEVICES=0 bash sh/test_time_scaling/standard/origin/grid_search_qwen3-4b.sh &
CUDA_VISIBLE_DEVICES=1 bash sh/test_time_scaling/standard/dapo/grid_search_qwen3-4b_dapo_step15.sh &
CUDA_VISIBLE_DEVICES=2 bash sh/test_time_scaling/standard/grpo/grid_search_qwen7b_grpo_step15.sh &
```

## Output Structure

### Results Directory
```
results/test_time_scaling/grid_search/{method}/{model}/
├── M1_T4_K16/, M2_T4_K16/, M4_T4_K16/
│   ├── spider_T1_results.json
│   ├── spider_T2_results.json
│   ├── spider_T3_results.json
│   ├── spider_T4_results.json
│   └── checkpoints/iter_*.pkl
├── grid_search_results.csv          # All metrics
└── grid_search_results_analysis.txt # Statistical analysis
```

### Logs Directory
```
logs/test_time_scaling/
└── grid_search_{model}_{method}_{timestamp}.log  # Main execution log
```

### Evaluation Results Directory
```
eval_res/spider/evolve/{method}/
└── spider-{model}-T{T}_M{M}_K{K}.log  # Evaluation logs for each config
```

Example: `eval_res/spider/evolve/dapo/spider-qwen3-4b-T2_M4_K16.log`

### Metrics in CSV
- greedy, maj@4, maj@8, maj@16
- pass@1, pass@4, pass@8, pass@16

## Customization

### Change GPU
Edit script: `export CUDA_VISIBLE_DEVICES=0` → change number

### Change Dataset Size
Edit script: `LIMIT=100` → change or remove for full dataset

### Change Model Path
Edit script: `MODEL_PATH="..."` → update path

## Regenerate Scripts

```bash
bash sh/test_time_scaling/generate_grid_search_scripts.sh
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Out of Memory | Reduce `LIMIT` in script (e.g., `LIMIT=50`) |
| Missing Model | Verify path: `ls models/qwen3-4b` or `ls checkpoints/8GPU-...` |
| Eval Errors | Check dataset: `ls data/Spider/` and `ls data/Spider/database/` |

## Technical Details

- **GPU Mode**: Single GPU for all models (`--tp-size 1`)
- **MoE**: qwen3-30b is MoE architecture, fits in 1 GPU
- **Dataset**: Spider dev (default: 100 samples)
- **Seed**: 42 (reproducible)
- **Temperature**: 0.8
- **Max Tokens**: 2048

---

**Version**: 2.0 | **Updated**: 2025-11-25
