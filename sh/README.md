# Shell Scripts Organization

This directory contains all training and inference scripts for the SQL-R2 project.

## Directory Structure

```
sh/
├── inference/              # All inference scripts organized by model
│   ├── qwen3B/            # Qwen2.5-Coder-3B-Instruct inference scripts
│   ├── qwen7B/            # Qwen2.5-Coder-7B-Instruct inference scripts
│   ├── qwen3_30b/         # Qwen3-30B inference scripts
│   ├── qwen3_4b/          # Qwen3-4B inference scripts
│   ├── omni7B/            # OmniSQL-7B inference scripts
│   ├── sql3B/             # SQL-3B inference scripts
│   ├── sql7B/             # SQL-7B inference scripts
│   └── gptoss20b/         # GPT-OSS-20B inference scripts
├── training/              # All training scripts
├── merge_checkpoints.sh   # Utility script for merging checkpoints
└── README.md              # This file
```

## Inference Scripts

Location: `sh/inference/`

Organized by model type into subdirectories. Each model has:
- **Trained model scripts**: For checkpoints from training (DRGRPO/GRPO/DAPO at different steps)
- **Origin scripts**: For base models from `models/` directory (with `-origin` suffix)

### Qwen2.5-Coder-3B-Instruct (`sh/inference/qwen3B/`)

**Trained models (12 scripts):**
- DRGRPO: `qwen3B_drgrpo_step{15,30,90}_inference.sh`
- GRPO: `qwen3B_grpo_step{15,30,90}_inference.sh`
- DAPO: `qwen3B_dapo_step{15,30}_inference.sh`

**Origin model (1 script):**
- `qwen3B_origin_inference.sh` - Base Qwen2.5-Coder-3B-Instruct model

### Qwen2.5-Coder-7B-Instruct (`sh/inference/qwen7B/`)

**Trained models (12 scripts):**
- DRGRPO: `qwen7B_drgrpo_step{15,30,90}_inference.sh`
- GRPO: `qwen7B_grpo_step{15,30,90}_inference.sh`
- DAPO: `qwen7B_dapo_step{15,30}_inference.sh`

**Origin model (1 script):**
- `qwen7B_origin_inference.sh` - Base Qwen2.5-Coder-7B-Instruct model

### Qwen3-30B (`sh/inference/qwen3_30b/`)

**Trained models (9 scripts):**
- DRGRPO: `qwen3_30b_drgrpo_step{15,30}_inference.sh`
- GRPO: `qwen3_30b_grpo_step{15,30}_inference.sh`
- DAPO: `qwen3_30b_dapo_step{15,30}_inference.sh`

**Origin model (1 script):**
- `qwen3_30b_origin_inference.sh` - Base Qwen3-30B model

### Qwen3-4B (`sh/inference/qwen3_4b/`)

**Trained models (9 scripts):**
- DRGRPO: `qwen3_4b_drgrpo_step{15,30}_inference.sh`
- GRPO: `qwen3_4b_grpo_step{15,30}_inference.sh`
- DAPO: `qwen3_4b_dapo_step{15,30}_inference.sh`

**Origin model (1 script):**
- `qwen3_4b_origin_inference.sh` - Base Qwen3-4B model

### OmniSQL-7B (`sh/inference/omni7B/`)

**Origin model (1 script):**
- `omni7B_origin_inference.sh` - Base OmniSQL-7B model

### SQL-3B (`sh/inference/sql3B/`)

**Origin model (1 script):**
- `sql3B_origin_inference.sh` - Base SQL-3B model

### SQL-7B (`sh/inference/sql7B/`)

**Origin model (1 script):**
- `sql7B_origin_inference.sh` - Base SQL-7B model

### GPT-OSS-20B (`sh/inference/gptoss20b/`)

**Origin model (1 script):**
- `gptoss20b_origin_inference.sh` - Base GPT-OSS-20B model

## GPU Allocation for Origin Models

Each origin model is assigned a dedicated single GPU to avoid conflicts:

| Model | GPU | Script |
|-------|-----|--------|
| qwen3B | 0 | `qwen3B/qwen3B_origin_inference.sh` |
| qwen7B | 1 | `qwen7B/qwen7B_origin_inference.sh` |
| qwen3_30b | 2 | `qwen3_30b/qwen3_30b_origin_inference.sh` |
| qwen3_4b | 3 | `qwen3_4b/qwen3_4b_origin_inference.sh` |
| omni7B | 4 | `omni7B/omni7B_origin_inference.sh` |
| sql3B | 5 | `sql3B/sql3B_origin_inference.sh` |
| sql7B | 6 | `sql7B/sql7B_origin_inference.sh` |
| gptoss20b | 7 | `gptoss20b/gptoss20b_origin_inference.sh` |

This allows all 8 origin models to run inference simultaneously without GPU conflicts.

### Total Inference Scripts: **36 scripts**
- 28 trained model scripts (checkpoints from DRGRPO/GRPO/DAPO)
- 8 origin model scripts (base models)

## Training Scripts

Location: `sh/training/`

Contains **15 training scripts**:

### Qwen2.5-Coder-3B-Instruct
- `train_8gpu_qwen3B_dapo.sh`
- `train_8gpu_qwen3B_dr.sh` (DRGRPO)
- `train_8gpu_qwen3B_rl.sh` (GRPO)

### Qwen2.5-Coder-7B-Instruct
- `train_8gpu_qwen7B_dapo.sh`
- `train_8gpu_qwen7B_dr.sh` (DRGRPO)
- `train_8gpu_qwen7B_rl.sh` (GRPO)

### Qwen3-30B
- `train_8gpu_qwen3-30b_dapo.sh`
- `train_8gpu_qwen3-30b_dr.sh` (DRGRPO)
- `train_8gpu_qwen3-30b_rl.sh` (GRPO)

### Qwen3-4B
- `train_8gpu_qwen3-4b_dapo.sh`
- `train_8gpu_qwen3-4b_dr.sh` (DRGRPO)
- `train_8gpu_qwen3-4b_rl.sh` (GRPO)

### OmniSQL-7B
- `train_8gpu_omni7B_dapo.sh`
- `train_8gpu_omni7B_dr.sh` (DRGRPO)
- `train_8gpu_omni7B_rl.sh` (GRPO)

## Batch Scripts

### Run All Origin Models

For convenience, a batch script is provided to run all 8 origin models in parallel:

```bash
# Run all origin models simultaneously
bash sh/inference/run_all_origin_models.sh

# Check status of running jobs
bash sh/inference/check_origin_status.sh
```

Each origin model will:
- Run on its dedicated GPU (0-7)
- Log to a separate file in `logs/inference/origin/`
- Process Spider Test, Spider Dev, and BIRD Dev datasets
- Run in background with nohup

See `sh/inference/README.md` for detailed usage.

## Usage

### Running Inference

**Trained models:**
```bash
# Qwen3B DRGRPO step 30
bash sh/inference/qwen3B/qwen3B_drgrpo_step30_inference.sh

# Qwen7B DAPO step 15
bash sh/inference/qwen7B/qwen7B_dapo_step15_inference.sh

# Qwen3-30B GRPO step 30
bash sh/inference/qwen3_30b/qwen3_30b_grpo_step30_inference.sh

# Qwen3-4B DAPO step 15
bash sh/inference/qwen3_4b/qwen3_4b_dapo_step15_inference.sh
```

**Origin (base) models:**
```bash
# Base Qwen2.5-Coder-3B-Instruct
bash sh/inference/qwen3B/qwen3B_origin_inference.sh

# Base Qwen2.5-Coder-7B-Instruct
bash sh/inference/qwen7B/qwen7B_origin_inference.sh

# Base OmniSQL-7B
bash sh/inference/omni7B/omni7B_origin_inference.sh

# Base SQL-3B
bash sh/inference/sql3B/sql3B_origin_inference.sh

# Base GPT-OSS-20B
bash sh/inference/gptoss20b/gptoss20b_origin_inference.sh
```

### Running Training

```bash
# Train Qwen3B with DAPO
bash sh/training/train_8gpu_qwen3B_dapo.sh

# Train Qwen7B with DRGRPO
bash sh/training/train_8gpu_qwen7B_dr.sh

# Train Qwen3-30B with GRPO
bash sh/training/train_8gpu_qwen3-30b_rl.sh
```

## Script Features

### Inference Scripts

All inference scripts:
- Run 3 parallel tasks (Spider Test, Spider Dev, BIRD Dev)
- Use data parallel mode for faster inference
- **Trained models**: Default configuration: 2 GPUs (CUDA_VISIBLE_DEVICES=6,7)
- **Origin models**: Single GPU per model (GPU 0-7, one GPU per model)
- Temperature: 0.8, N: 16 generations per prompt
- Logs organized by model: `logs/inference/{model_name}/`
- Log filenames include model and algorithm: `{dataset}-{model_name}-{timestamp}.log`
- Results saved to `results/`

**Output naming convention:**
- Trained models: `{dataset}{mode}-dp-{model_name}_{algo}_step{N}-generated_sql.json`
- Origin models: `{dataset}{mode}-dp-{model_name}_origin-generated_sql.json`

Examples:
- `results/spiderdev-dp-qwen3B_drgrpo_step30-generated_sql.json`
- `results/birddev-dp-qwen3B_origin-generated_sql.json`

### Training Scripts

All training scripts:
- 8 GPU training configuration
- Logs saved to `logs/training/`
- Checkpoints saved to `checkpoints/`
- Metrics logged to `logs/metrics/`

## Regenerating Inference Scripts

To regenerate all inference scripts (e.g., after adding new checkpoints or models):

```bash
cd /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2
python generate_inference_scripts.py
```

This will:
1. Generate scripts for all trained checkpoints in `checkpoints/`
2. Generate origin scripts for all base models in `models/`
3. Organize scripts into appropriate subdirectories under `sh/inference/`

## Notes

- The inference scripts are auto-generated from the template in `generate_inference_scripts.py`
- All scripts use the data parallel inference method (`src/inference_dp.py`)
- Make sure to adjust `CUDA_VISIBLE_DEVICES` in scripts if your GPU configuration differs
- Origin models point to `models/` directory, trained models point to `checkpoints/` directory
