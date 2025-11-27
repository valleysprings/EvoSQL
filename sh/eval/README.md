# Evaluation Directory

This directory contains evaluation scripts and tools for SQL-R2 models.

## Quick Start

**All scripts must be run from the project root directory!**

```bash
# Navigate to project root
cd /path/to/SQL-R2

# BIRD evaluation
bash sh/eval/script/origin/eval_bird-qwen3B-origin.sh

# Spider evaluation
bash sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh

# Monitor progress
tail -f eval_res/bird/origin/qwen3B/bird-qwen3B-all_metrics.log
```

## Directory Structure

```
SQL-R2/                                # Project root (run all scripts from here)
├── data/                              # Datasets
│   ├── BIRD/
│   └── Spider/
├── results/                           # Inference results
│   ├── birddev-dp-*.json
│   └── spiderdev-dp-*.json
├── eval_res/                          # Evaluation logs and results
│   ├── bird/
│   │   ├── origin/
│   │   ├── grpo/
│   │   └── drgrpo/
│   └── spider/
│       ├── origin/
│       ├── grpo/
│       └── drgrpo/
└── sh/eval/                           # Evaluation scripts and analysis
    ├── README.md                      # This file
    ├── script/                        # Evaluation scripts
    │   ├── origin/
    │   ├── qwen3b/
    │   ├── qwen3-4b/
    │   ├── qwen3-30b/
    │   ├── qwen7b/
    │   └── templates/
    ├── bird/                          # BIRD error analysis files
    │   └── *_exec0_*.{txt,csv}
    └── spider/                        # Spider error analysis files
        └── *_exec0_*.{txt,csv}
```

## Available Scripts

**48 evaluation scripts** covering:
- **4 models**: qwen3B, qwen7B, qwen3-4b, qwen3-30b
- **2 algorithms**: GRPO, DRGRPO
- **3 checkpoints**: step15, step30, step90
- **2 datasets**: BIRD, Spider

## Usage Examples

### BIRD Evaluation

```bash
cd /path/to/SQL-R2

# Origin model
bash sh/eval/script/origin/eval_bird-qwen3B-origin.sh

# Trained model
bash sh/eval/script/qwen3b/eval_bird-qwen3B-grpo-step15.sh

# View logs
tail -f eval_res/bird/origin/qwen3B/bird-qwen3B-all_metrics.log

# View error analysis
ls sh/eval/bird/*qwen3B*_exec0_*
```

### Spider Evaluation

```bash
cd /path/to/SQL-R2

# Origin model
bash sh/eval/script/origin/eval_spider-qwen3B-origin.sh

# Trained model
bash sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh

# View logs
tail -f eval_res/spider/origin/qwen3B/dev_spider-qwen3B-gre.log

# View error analysis
ls sh/eval/spider/*qwen3B*_exec0_*
```

### Batch Evaluation

```bash
# Run all BIRD evaluations (38 models, parallel execution)
bash sh/eval/run_all_bird_evals.sh

# Run all SPIDER evaluations (39 models)
bash sh/eval/run_all_spider_evals.sh

# Background execution (recommended)
nohup bash sh/eval/run_all_bird_evals.sh > logs/batch_eval/bird_nohup.log 2>&1 &

# Monitor batch progress
tail -f logs/batch_eval/bird_batch.log
cat logs/batch_eval/bird_progress.txt
```

## Output Files

| File Type | Location | Example |
|-----------|----------|---------|
| Inference Results | `results/` | `birddev-dp-qwen3B_origin-generated_sql.json` |
| Evaluation Logs | `eval_res/` | `eval_res/bird/origin/qwen3B/*.log` |
| BIRD Error Analysis | `sh/eval/bird/` | `sh/eval/bird/*_exec0_index.txt` |
| Spider Error Analysis | `sh/eval/spider/` | `sh/eval/spider/*_exec0_details.csv` |

## all_metrics Mode

All evaluation scripts use optimized `all_metrics` mode:

- Single Python process calculates all metrics
- SQL executed once, results shared across metrics
- All modes save exec0 files
- ~30-40% faster execution

### Generated Error Analysis Files

```
sh/eval/spider/
├── {model}_pred_greedy_search_sqls_exec0_*.{txt,csv}
├── {model}_pred_major_voting_4_sqls_exec0_*.{txt,csv}
├── {model}_pred_major_voting_8_sqls_exec0_*.{txt,csv}
├── {model}_pred_major_voting_16_sqls_exec0_*.{txt,csv}
├── {model}_pred_pass_at_1_sqls_exec0_*.{txt,csv}
├── {model}_pred_pass_at_4_sqls_exec0_*.{txt,csv}
├── {model}_pred_pass_at_8_sqls_exec0_*.{txt,csv}
├── {model}_pred_pass_at_16_sqls_exec0_*.{txt,csv}
└── {model}_all_metrics_summary.txt
```

## Error Pattern Analysis

### Analysis Strategies (8 modes)
1. **Greedy**: Greedy search (pass@1)
2. **Pass@1/4/8/16**: K samples, at least 1 correct
3. **Maj@4/8/16**: K samples, majority voting

### Four-Level Analysis

| Level | Purpose | Location |
|-------|---------|----------|
| Level 1: Config | 8 strategies comparison per model | `analysis_*/1_config_level/` |
| Level 2: Step | Training steps comparison | `analysis_*/2_step_comparison/` |
| Level 3: Method | DAPO/DRGRPO/GRPO/Origin comparison | `analysis_*/3_method_comparison/` |
| Level 4: Difficulty | Question difficulty grading | `analysis_*/4_difficulty_analysis/` |

### Quick Analysis Commands

```bash
# View config-level analysis
cat sh/eval/analysis_bird/1_config_level/qwen3_30b_drgrpo_step15/analysis.txt

# View step comparison
cat sh/eval/analysis_bird/2_step_comparison/qwen3_30b_drgrpo_steps.txt

# View method comparison
cat sh/eval/analysis_bird/3_method_comparison/qwen3_30b_methods.txt

# View difficulty analysis
cat sh/eval/analysis_bird/4_difficulty_analysis/difficulty_report.txt

# Regenerate analysis reports
python tools/unified_error_analyzer.py
```

## Troubleshooting

### Error: Please run this script from the project root directory

```bash
cd /path/to/SQL-R2  # Ensure correct directory
bash sh/eval/script/...
```

### Error: No such file or directory: 'results/...'

```bash
# Run inference first
bash sh/inference/origin/qwen3B_origin_inference.sh

# Then run evaluation
bash sh/eval/script/origin/eval_bird-qwen3B-origin.sh
```

### Error: Permission denied

```bash
chmod +x sh/eval/script/origin/*.sh
```

### Monitor Running Evaluations

```bash
# View running evaluation processes
ps aux | grep evaluation_bird_post.py
ps aux | grep evaluation_spider_post.py

# View GPU usage
watch -n 1 nvidia-smi
```

## Performance

- **BIRD**: 30-45 minutes (6-8x faster with all_metrics)
- **Spider**: 5-8 minutes (6-8x faster with all_metrics)

## Utility Tools

```bash
# Extract evaluation results
python tools/extract_results_generic.py --model qwen3B --algo grpo --step step15

# Regenerate all evaluation scripts
python tools/generate_optimized_scripts.py
```
