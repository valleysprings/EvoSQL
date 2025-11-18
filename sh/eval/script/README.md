# Evaluation Scripts Organization

This directory contains evaluation scripts organized by model type.

## Directory Structure

```
script/
├── qwen3b/          # Qwen 3B trained model scripts (12 scripts)
├── qwen7b/          # Qwen 7B trained model scripts (12 scripts)
├── qwen3-4b/        # Qwen3 4B trained model scripts (12 scripts)
├── qwen3-30b/       # Qwen3 30B trained model scripts (12 scripts)
├── origin/          # Origin (base) model scripts (16 scripts)
└── templates/       # Template scripts
```

## Script Naming Convention

**Trained models:** `eval_{dataset}-{model}-{algorithm}-step{N}.sh`
- **Datasets**: `bird`, `spider`
- **Models**: `qwen3B`, `qwen7B`, `qwen3-4b`, `qwen3-30b`
- **Algorithms**: `grpo`, `drgrpo`, `dapo`
- **Steps**: `15`, `30`, `90` (training checkpoint steps)

**Origin models:** `eval_{dataset}-{model}-origin.sh`
- **Datasets**: `bird`, `spider`
- **Models**: `qwen3B`, `qwen7B`, `qwen3-30b`, `qwen3-4b`, `omni7B`, `sql3B`, `sql7B`, `gptoss20b`

## Models

### qwen3b (12 scripts)
- Base Qwen 3B model
- Contains BIRD and Spider evaluation scripts
- Both GRPO and DRGRPO variants
- Checkpoints at steps 15, 30, 90

### qwen7b (12 scripts)
- Base Qwen 7B model
- Contains BIRD and Spider evaluation scripts
- Both GRPO and DRGRPO variants
- Checkpoints at steps 15, 30, 90

### qwen3-4b (12 scripts)
- Qwen3 series 4B model
- Contains BIRD and Spider evaluation scripts
- Both GRPO and DRGRPO variants
- Checkpoints at steps 15, 30, 90

### qwen3-30b (12 scripts)
- Qwen3 series 30B model
- Contains BIRD and Spider evaluation scripts
- Both GRPO and DRGRPO variants
- Checkpoints at steps 15, 30, 90

### origin (16 scripts)
- Base/origin models from `models/` directory
- 8 models × 2 datasets (BIRD + Spider) = 16 scripts
- Models:
  - **qwen3B**: Qwen2.5-Coder-3B-Instruct (base)
  - **qwen7B**: Qwen2.5-Coder-7B-Instruct (base)
  - **qwen3_30b**: Qwen3-30B (base)
  - **qwen3_4b**: Qwen3-4B (base)
  - **omni7B**: OmniSQL-7B
  - **sql3B**: SQL-3B
  - **sql7B**: SQL-7B
  - **gptoss20b**: GPT-OSS-20B

## Usage

### Trained Models

To run an evaluation script for a trained model:

```bash
# Example: Run BIRD evaluation for qwen3-4b DRGRPO at step 15
bash script/qwen3-4b/eval_bird-qwen3-4b-drgrpo-step15.sh

# Example: Run Spider evaluation for qwen7b GRPO at step 30
bash script/qwen7b/eval_spider-qwen7B-grpo-step30.sh
```

### Origin Models

To run an evaluation script for an origin (base) model:

```bash
# Example: Run BIRD evaluation for qwen3B origin model
bash script/origin/eval_bird-qwen3B-origin.sh

# Example: Run Spider evaluation for gptoss20b origin model
bash script/origin/eval_spider-gptoss20b-origin.sh

# Example: Run BIRD evaluation for omni7B origin model
bash script/origin/eval_bird-omni7B-origin.sh
```

## Templates

The `templates/` directory contains template scripts that can be used as a reference for creating new evaluation scripts:
- `eval_bird_optimized_template.sh`: Optimized template for BIRD evaluation
