# Inference Scripts

This directory contains inference scripts for all models, organized by model type.

## Directory Structure

```
inference/
├── qwen3B/                          # Qwen2.5-Coder-3B-Instruct
├── qwen7B/                          # Qwen2.5-Coder-7B-Instruct
├── qwen3_30b/                       # Qwen3-30B
├── qwen3_4b/                        # Qwen3-4B
├── omni7B/                          # OmniSQL-7B
├── sql3B/                           # SQL-3B
├── sql7B/                           # SQL-7B
├── gptoss20b/                       # GPT-OSS-20B
├── run_all_origin_models.sh        # Run all origin models in parallel
├── check_origin_status.sh          # Check status of running jobs
└── README.md                        # This file
```

## Quick Start - Run All Origin Models

### 1. Launch All Origin Models in Parallel

```bash
cd /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2
bash sh/inference/run_all_origin_models.sh
```

This will:
- Launch inference for all 8 origin models simultaneously
- Each model uses a dedicated GPU (0-7)
- Each model's output is logged to a separate file
- All logs are saved to `logs/inference/origin/`

### 2. Check Running Status

```bash
bash sh/inference/check_origin_status.sh
```

This displays:
- Running inference processes with PIDs
- GPU utilization for all GPUs
- Latest log files
- Generated result files

### 3. Monitor Logs

```bash
# Monitor all origin model logs
tail -f logs/inference/origin/*.log

# Monitor specific model
tail -f logs/inference/origin/qwen3B_origin_*.log

# Monitor GPU usage
watch -n 1 nvidia-smi
```

## GPU Allocation for Origin Models

Each origin model is assigned a dedicated single GPU:

| Model | GPU | Script Path |
|-------|-----|-------------|
| qwen3B | 0 | `qwen3B/qwen3B_origin_inference.sh` |
| qwen7B | 1 | `qwen7B/qwen7B_origin_inference.sh` |
| qwen3_30b | 2 | `qwen3_30b/qwen3_30b_origin_inference.sh` |
| qwen3_4b | 3 | `qwen3_4b/qwen3_4b_origin_inference.sh` |
| omni7B | 4 | `omni7B/omni7B_origin_inference.sh` |
| sql3B | 5 | `sql3B/sql3B_origin_inference.sh` |
| sql7B | 6 | `sql7B/sql7B_origin_inference.sh` |
| gptoss20b | 7 | `gptoss20b/gptoss20b_origin_inference.sh` |

## Individual Model Inference

### Origin Models

Run a single origin model:

```bash
# Qwen3B origin
bash sh/inference/qwen3B/qwen3B_origin_inference.sh

# Qwen7B origin
bash sh/inference/qwen7B/qwen7B_origin_inference.sh

# GPT-OSS-20B origin
bash sh/inference/gptoss20b/gptoss20b_origin_inference.sh
```

### Trained Models

Run a trained model checkpoint:

```bash
# Qwen3B DRGRPO step 30
bash sh/inference/qwen3B/qwen3B_drgrpo_step30_inference.sh

# Qwen7B DAPO step 15
bash sh/inference/qwen7B/qwen7B_dapo_step15_inference.sh

# Qwen3-30B GRPO step 30
bash sh/inference/qwen3_30b/qwen3_30b_grpo_step30_inference.sh
```

## Output Files

### Inference Results

Results are saved to `results/` directory:

**Origin models:**
- `spiderdev-dp-{model}_origin-generated_sql.json`
- `spidertest-dp-{model}_origin-generated_sql.json`
- `birddev-dp-{model}_origin-generated_sql.json`

**Trained models:**
- `spiderdev-dp-{model}_{algo}_step{N}-generated_sql.json`
- `spidertest-dp-{model}_{algo}_step{N}-generated_sql.json`
- `birddev-dp-{model}_{algo}_step{N}-generated_sql.json`

### Logs

Logs are organized by model in `logs/inference/{model_name}/`:

**Log directory structure:**
```
logs/inference/
├── qwen3B_drgrpo_step30/
│   ├── spidertest-qwen3B_drgrpo_step30-{timestamp}.log
│   ├── spiderdev-qwen3B_drgrpo_step30-{timestamp}.log
│   └── birddev-qwen3B_drgrpo_step30-{timestamp}.log
├── qwen3B_origin/
│   ├── spidertest-qwen3B_origin-{timestamp}.log
│   ├── spiderdev-qwen3B_origin-{timestamp}.log
│   └── birddev-qwen3B_origin-{timestamp}.log
└── ...
```

**Naming convention:**
- Log directory: `logs/inference/{model_name}/`
- Log files: `{dataset}-{model_name}-{timestamp}.log`

This structure makes it easy to:
- Find all logs for a specific model
- Track different runs by timestamp
- Monitor specific algorithms or datasets

## Inference Configuration

All inference scripts run:
- **3 parallel tasks**: Spider Test, Spider Dev, BIRD Dev
- **Temperature**: 0.8
- **N (generations)**: 16 per prompt
- **Output format**: JSON

**GPU configuration:**
- **Origin models**: 1 GPU per model (dedicated)
- **Trained models**: 2 GPUs per script (CUDA_VISIBLE_DEVICES=6,7)

## Troubleshooting

### Stop all inference processes

```bash
pkill -f inference_dp.py
```

### Check if processes are running

```bash
ps aux | grep inference_dp.py | grep -v grep
```

### Check GPU memory

```bash
nvidia-smi
```

### Clean up old logs

```bash
# Remove logs older than 7 days
find logs/inference/origin -name "*.log" -mtime +7 -delete
```

## Script Features

### `run_all_origin_models.sh`

- Launches all 8 origin models in parallel
- Each model runs in background with nohup
- Separate log file for each model
- Displays PIDs and log paths
- Shows helpful monitoring commands

### `check_origin_status.sh`

- Shows running inference processes
- Displays GPU utilization and memory
- Lists recent log files
- Shows generated result files
- Provides useful troubleshooting commands

## Examples

### Run all origin models and check status

```bash
# Start all models
bash sh/inference/run_all_origin_models.sh

# Wait a few seconds, then check status
sleep 5
bash sh/inference/check_origin_status.sh

# Monitor all logs
tail -f logs/inference/origin/*.log
```

### Run specific models only

```bash
# Run just small models on GPUs 0-3
bash sh/inference/qwen3B/qwen3B_origin_inference.sh &
bash sh/inference/qwen7B/qwen7B_origin_inference.sh &
bash sh/inference/qwen3_4b/qwen3_4b_origin_inference.sh &
bash sh/inference/sql3B/sql3B_origin_inference.sh &
```

### Check specific model progress

```bash
# Monitor specific model (all datasets)
tail -f logs/inference/qwen3B_drgrpo_step30/*.log

# Check specific model's Spider test log
tail -100 logs/inference/qwen3B_drgrpo_step30/spidertest-qwen3B_drgrpo_step30-*.log

# Monitor all DRGRPO models
tail -f logs/inference/*_drgrpo_*/*.log

# Check for errors across all logs
grep -r -i error logs/inference/

# Check completion for specific model
grep "All 3 tasks running successfully" logs/inference/qwen3B_origin/*.log

# List all logs for a model
ls -lh logs/inference/qwen3_4b_drgrpo_step30/
```

## Notes

- Origin models use GPUs 0-7, so trained model scripts (using GPUs 6-7) should not run simultaneously
- Each inference task generates ~16 SQL responses per input
- Expected runtime: varies by model size and dataset
- Results are automatically saved with timestamps
