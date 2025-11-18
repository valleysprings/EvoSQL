# Evaluation Directory

This directory contains evaluation scripts and tools for SQL-R1 models.

## 📚 Documentation

For complete evaluation documentation, see:
- **[../doc/EVALUATION_GUIDE.md](../doc/EVALUATION_GUIDE.md)** - Comprehensive evaluation guide
- **[../doc/INDEX.md](../doc/INDEX.md)** - All documentation index
- **[script/README.md](script/README.md)** - Evaluation scripts organization

## 🚀 Quick Start

```bash
# BIRD evaluation (30-45 min, all metrics)
bash script/qwen3b/eval_bird-qwen3B-grpo-step15.sh

# Spider evaluation (5-8 min, dev+test)
bash script/qwen7b/eval_spider-qwen7B-grpo-step30.sh
```

## 📁 Directory Structure

```
eval/
├── README.md              # This file
├── script/                # Evaluation scripts organized by model
│   ├── qwen3b/           # Qwen 3B scripts (12)
│   ├── qwen7b/           # Qwen 7B scripts (12)
│   ├── qwen3-4b/         # Qwen3 4B scripts (12)
│   ├── qwen3-30b/        # Qwen3 30B scripts (12)
│   └── templates/        # Script templates
├── tools/                 # Utility scripts (7 tools)
│   ├── extract_*.py      # Result extraction scripts
│   └── generate_*.py     # Script generation tools
├── log/                   # Evaluation logs
├── results/               # Evaluation results
└── src/                   # Evaluation source code (if present)
```

## 📊 Available Scripts

**48 evaluation scripts** covering:
- **4 models**: qwen3B, qwen7B, qwen3-4b, qwen3-30b
- **2 algorithms**: GRPO, DRGRPO
- **3 checkpoints**: step15, step30, step90
- **2 datasets**: BIRD, Spider

## ⚡ Performance

- **BIRD**: 30-45 minutes (6-8x faster)
- **Spider**: 5-8 minutes (6-8x faster)

## 🔍 Example Usage

```bash
# Navigate to eval directory
cd /path/to/SQL-R2/eval

# Run BIRD evaluation
bash script/qwen3b/eval_bird-qwen3B-grpo-step15.sh

# Monitor progress
tail -f log/bird/grpo/step15/bird-qwen3b-all_metrics.log

# Check results
cat results/birddev-dp-qwen3b_grpo_step15_all_metrics_summary.txt
```

## 🔧 Utility Tools

Extract results and generate scripts:

```bash
# Extract evaluation results
python tools/extract_results_generic.py --model qwen3B --algo grpo --step step15

# Regenerate all evaluation scripts
python tools/generate_optimized_scripts.py
```

See **[tools/README.md](tools/README.md)** for complete tool documentation.

## 📖 More Information

For detailed instructions, troubleshooting, and best practices, see:
- **[../doc/EVALUATION_GUIDE.md](../doc/EVALUATION_GUIDE.md)** - Complete evaluation guide
- **[tools/README.md](tools/README.md)** - Utility tools documentation
