# Evaluation Scripts - Usage Guide

## 📁 Directory Structure

```
sh/eval/
├── USAGE.md              # This file
├── README.md             # Overview and quick start
├── script/               # Evaluation scripts by model
│   ├── origin/          # Base model evaluation scripts (16 scripts)
│   ├── qwen3b/          # Qwen 3B evaluation scripts (12 scripts)
│   ├── qwen3-4b/        # Qwen3 4B evaluation scripts (16 scripts)
│   ├── qwen3-30b/       # Qwen3 30B evaluation scripts (16 scripts)
│   ├── qwen7b/          # Qwen 7B evaluation scripts (12 scripts)
│   └── templates/       # Script templates
├── tools/               # Result extraction and script generation tools
│   ├── extract_*.py     # Result extraction scripts
│   └── generate_*.py    # Script generation tools
├── log/                 # Evaluation logs (organized by dataset/algo/step)
└── spider/              # Spider evaluation results
```

## 🚀 Quick Start

All eval scripts should be run from the **project root directory**:

```bash
cd /path/to/SQL-R2

# Run a Spider evaluation
bash sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh

# Run a BIRD evaluation
bash sh/eval/script/qwen3b/eval_bird-qwen3B-grpo-step15.sh

# Run origin model evaluation
bash sh/eval/script/origin/eval_spider-qwen3B-origin.sh
```

## ⚠️ Important Notes

### Working Directory

**ALWAYS run scripts from the project root directory**, not from `sh/eval/`!

```bash
# ✅ CORRECT
cd /path/to/SQL-R2
bash sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh

# ❌ WRONG - Will cause path errors!
cd /path/to/SQL-R2/sh/eval
bash script/qwen3b/eval_spider-qwen3B-grpo-step15.sh
```

### Path Structure

All scripts use **relative paths** from project root:
- Data: `../../data/` (from script location)
- Results: `../../results/`
- Logs: `../../log/`
- Source: `../../src/`

The refactored scripts automatically calculate the correct relative paths based on their location in `sh/eval/script/`.

## 📊 Available Evaluations

### Origin Models (Base Models)
Located in: `sh/eval/script/origin/`

**8 models × 2 datasets = 16 scripts**

Models:
- qwen3B, qwen7B, qwen3-4b, qwen3-30b
- sql3B, sql7B
- omni7B
- gptoss20b

Example:
```bash
bash sh/eval/script/origin/eval_spider-qwen3B-origin.sh
bash sh/eval/script/origin/eval_bird-qwen7B-origin.sh
```

### Trained Models
Located in: `sh/eval/script/{model}/`

**4 models × 2 datasets × 2-3 algorithms × 3 steps**

Algorithms:
- GRPO (Group Relative Policy Optimization)
- DRGRPO (Diversified Reward GRPO)
- DAPO (only for some models)

Checkpoints: step15, step30, step90

Example:
```bash
# Qwen 3B - GRPO - Step 15
bash sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh
bash sh/eval/script/qwen3b/eval_bird-qwen3B-grpo-step15.sh

# Qwen 7B - DRGRPO - Step 30
bash sh/eval/script/qwen7b/eval_spider-qwen7B-drgrpo-step30.sh
bash sh/eval/script/qwen7b/eval_bird-qwen7B-drgrpo-step30.sh
```

## 🔧 Utility Tools

### Extract Results

Extract evaluation results from log files:

```bash
cd /path/to/SQL-R2

# Extract results for specific model/algo/step
python sh/eval/tools/extract_results_generic.py \
    --model qwen3B \
    --algo grpo \
    --step step15

# Extract origin model results
python sh/eval/tools/extract_origin_results.py
```

### Generate Scripts

Regenerate evaluation scripts (if templates are modified):

```bash
cd /path/to/SQL-R2

# Generate all optimized evaluation scripts
python sh/eval/tools/generate_optimized_scripts.py

# Generate origin model evaluation scripts
python sh/eval/tools/generate_origin_eval_scripts.py
```

## 📈 Monitoring Progress

### Check Logs

Spider logs:
```bash
# Real-time monitoring
tail -f log/spider/grpo/step15/dev_spider-qwen3b-gre.log

# View all logs
ls -lh log/spider/grpo/step15/
```

BIRD logs:
```bash
# Real-time monitoring
tail -f log/bird/grpo/step15/bird-qwen3b-all_metrics.log

# View all logs
ls -lh log/bird/grpo/step15/
```

### Check Results

```bash
# List recent results
ls -lht results/*-generated_sql.json | head -10

# View specific result file
cat results/spiderdev-dp-qwen3b_grpo_step15-generated_sql.json
```

## 🔍 Evaluation Modes

### Spider Evaluation

Each script runs **8 parallel evaluations** for both dev and test sets:
- Greedy search
- Major voting (k=4, 8, 16)
- Pass@k (k=1, 4, 8, 16)

Total: 2 sets × 8 modes = 16 parallel processes

### BIRD Evaluation

Uses optimized `all_metrics` mode:
- Runs all metrics in a single pass
- 6-8x faster than individual evaluations
- Outputs: greedy, major voting, pass@k

## 🐛 Troubleshooting

### Path Errors

**Error:** `FileNotFoundError: [Errno 2] No such file or directory: 'data/Spider/database'`

**Solution:** Make sure you're running from project root:
```bash
cd /path/to/SQL-R2  # Not sh/eval/!
bash sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh
```

### Missing Results

**Error:** Script completes but no results in `results/` directory

**Solution:**
1. Check if inference has been run:
   ```bash
   ls -lh results/*-generated_sql.json
   ```
2. Verify the result file path in the script matches the actual file
3. Check logs for errors:
   ```bash
   tail -100 log/spider/grpo/step15/*.log
   ```

### Permission Denied

**Error:** `bash: sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh: Permission denied`

**Solution:**
```bash
chmod +x sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh
# Or run with bash explicitly:
bash sh/eval/script/qwen3b/eval_spider-qwen3B-grpo-step15.sh
```

## 📚 Related Documentation

- **[README.md](README.md)** - Overview and quick start
- **[script/README.md](script/README.md)** - Script organization details
- **[tools/README.md](tools/README.md)** - Utility tools documentation
- **[../../doc/EVALUATION_GUIDE.md](../../doc/EVALUATION_GUIDE.md)** - Complete evaluation guide

## 🎯 Best Practices

1. **Always run from project root** - Scripts use relative paths
2. **Monitor logs** - Use `tail -f` to watch progress
3. **Check disk space** - Results and logs can be large
4. **Run in parallel** - Scripts are designed for parallel execution
5. **Extract results** - Use tools to parse and compare results

## 📞 Support

For issues:
1. Check you're running from project root
2. Verify paths in script match your setup
3. Review logs for error messages
4. Consult [EVALUATION_GUIDE.md](../../doc/EVALUATION_GUIDE.md) for details

---

**Location:** `sh/eval/`
**Total Scripts:** 81 evaluation scripts + 7 utility tools
**Supported Models:** 8 models (4 base sizes + 4 specialized)
**Datasets:** Spider (dev + test), BIRD (dev)
