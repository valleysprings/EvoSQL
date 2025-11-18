# Evaluation Tools

This directory contains utility scripts for evaluation result extraction, metrics analysis, and script generation.

## 📊 Result Extraction Scripts

### Individual Checkpoint Extractors

Extract evaluation results from log files for specific training checkpoints:

**extract_grpo_step15_results.py**
```bash
# Extract GRPO step 15 evaluation results
python tools/extract_grpo_step15_results.py
```
Extracts results from `log/spider/grpo/step15/` and `log/bird/grpo/step15/`

**extract_grpo_step30_results.py**
```bash
# Extract GRPO step 30 evaluation results
python tools/extract_grpo_step30_results.py
```
Extracts results from `log/spider/grpo/step30/` and `log/bird/grpo/step30/`

**extract_grpo_step90_results.py**
```bash
# Extract GRPO step 90 evaluation results
python tools/extract_grpo_step90_results.py
```
Extracts results from `log/spider/grpo/step90/` and `log/bird/grpo/step90/`

**Output Format:**
Each script parses log files and extracts:
- Execution accuracy
- Major voting results (k=4, 8, 16)
- Pass@k metrics (k=1, 4, 8, 16)
- Greedy search accuracy

### Generic Result Extractor

**extract_results_generic.py**
```bash
# Extract results for any model/algorithm/checkpoint
python tools/extract_results_generic.py --model qwen3B --algo grpo --step step15
python tools/extract_results_generic.py --model qwen7B --algo drgrpo --step step30
```

**Features:**
- Flexible model/algorithm/checkpoint selection
- Works with both Spider and BIRD benchmarks
- Parses various log formats
- Outputs structured results

**Usage:**
```bash
python tools/extract_results_generic.py \
    --model MODEL_NAME \
    --algo {grpo,drgrpo} \
    --step {step15,step30,step90}
```

### Metrics Extractor

**extract_metrics.py**
```bash
# Extract specific metrics from logs
python tools/extract_metrics.py --log_dir log/bird/grpo/step15
```

**Features:**
- Extract specific metric types
- Support for custom log directories
- CSV/JSON output formats

## 🔧 Script Generation Tools

### Optimized Script Generator

**generate_optimized_scripts.py**
```bash
# Generate all optimized evaluation scripts (48 scripts)
python tools/generate_optimized_scripts.py
```

**What it generates:**
- 24 BIRD evaluation scripts (4 models × 2 algos × 3 steps)
- 24 Spider evaluation scripts (4 models × 2 algos × 3 steps)
- Scripts use optimized `all_metrics` mode for BIRD
- Scripts use parallel evaluation for Spider

**Models:** qwen3B, qwen7B, qwen3-4b, qwen3-30b
**Algorithms:** grpo, drgrpo
**Checkpoints:** step15, step30, step90

**Output:** Scripts placed in `eval/script/{model}/`

### Origin Eval Script Generator

**generate_origin_eval_scripts.py**
```bash
# Generate evaluation scripts for base/origin models
python tools/generate_origin_eval_scripts.py
```

**What it generates:**
- Evaluation scripts for untrained base models
- Useful for baseline comparisons
- Follows same structure as optimized scripts

## 📖 Usage Examples

### Extract Results Workflow

```bash
# 1. Run evaluation
bash script/qwen3b/eval_bird-qwen3B-grpo-step15.sh

# 2. Extract results
python tools/extract_results_generic.py \
    --model qwen3b \
    --algo grpo \
    --step step15

# 3. View extracted metrics
cat results/extracted_metrics_qwen3b_grpo_step15.txt
```

### Batch Extract Results

```bash
# Extract results for all steps of a model
for STEP in step15 step30 step90; do
    python tools/extract_results_generic.py \
        --model qwen7B \
        --algo grpo \
        --step $STEP
done
```

### Regenerate All Scripts

```bash
# Regenerate all 48 optimized evaluation scripts
python tools/generate_optimized_scripts.py

# Verify scripts were created
ls script/qwen3b/ | wc -l  # Should show 12
ls script/qwen7b/ | wc -l  # Should show 12
```

## 📋 Script Descriptions

| Script | Purpose | Input | Output |
|--------|---------|-------|--------|
| extract_grpo_step15_results.py | Extract step 15 results | log/*/grpo/step15/ | Console output |
| extract_grpo_step30_results.py | Extract step 30 results | log/*/grpo/step30/ | Console output |
| extract_grpo_step90_results.py | Extract step 90 results | log/*/grpo/step90/ | Console output |
| extract_results_generic.py | Extract any checkpoint | Command line args | Structured output |
| extract_metrics.py | Extract specific metrics | Log directory | CSV/JSON |
| generate_optimized_scripts.py | Generate eval scripts | Config in script | 48 .sh files |
| generate_origin_eval_scripts.py | Generate origin scripts | Config in script | .sh files |

## 🔍 Understanding Log Formats

### BIRD Log Format
```
================================================================================
FINAL RESULTS SUMMARY (sampling_num=16)
================================================================================
Greedy Search:        0.6543 (65.43%)
--------------------------------------------------------------------------------
Major Voting (k= 4):  0.6712 (67.12%)
Major Voting (k= 8):  0.6823 (68.23%)
Major Voting (k=16):  0.6891 (68.91%)
--------------------------------------------------------------------------------
Pass@ 1:              0.6543 (65.43%)
Pass@ 4:              0.7234 (72.34%)
Pass@ 8:              0.7456 (74.56%)
Pass@16:              0.7612 (76.12%)
================================================================================
```

### Spider Log Format
```
execution            0.5806               0.4709               0.3333               0.2530               0.4391
                     ↑ easy               ↑ medium             ↑ hard               ↑ extra              ↑ all
```

## 🛠️ Customization

### Modify Extraction Logic

To extract additional metrics or change parsing logic:

1. Copy `extract_results_generic.py` to a new file
2. Modify the parsing functions:
   - `extract_execution_all()` - for Spider execution accuracy
   - `extract_pass_at_k()` - for Pass@k metrics
   - `extract_bird_metrics()` - for BIRD all_metrics output
3. Run your custom extractor

### Add New Models/Algorithms

To generate scripts for new models:

1. Edit `generate_optimized_scripts.py`
2. Add model to `MODELS` list:
   ```python
   MODELS = [
       # ... existing models
       {"name": "new_model", "full_name": "NewModel-Path", "gpus": 4},
   ]
   ```
3. Run: `python tools/generate_optimized_scripts.py`

## 📊 Result Aggregation

### Compare Checkpoints

```bash
# Extract and compare all checkpoints
echo "Model,Step,Greedy,MV-16,Pass@16" > comparison.csv
for STEP in step15 step30 step90; do
    python tools/extract_results_generic.py \
        --model qwen7B --algo grpo --step $STEP \
        >> comparison.csv
done
```

### Aggregate Multiple Models

```bash
# Compare all models at step 30
for MODEL in qwen3b qwen7b qwen3-4b qwen3-30b; do
    echo "=== $MODEL ==="
    python tools/extract_results_generic.py \
        --model $MODEL --algo grpo --step step30
done
```

## 🐛 Troubleshooting

### Log File Not Found

**Error:** `FileNotFoundError: log/bird/grpo/step15/...`

**Solution:**
```bash
# Make sure evaluation has run
bash script/qwen3b/eval_bird-qwen3B-grpo-step15.sh

# Verify log files exist
ls log/bird/grpo/step15/
```

### Parse Error

**Error:** `ValueError: could not convert string to float`

**Solution:**
- Check log file format matches expected pattern
- Verify evaluation completed successfully
- Look for error messages in log files

### No Results Extracted

**Issue:** Script runs but outputs nothing

**Solution:**
```bash
# Check log files contain results
grep -i "execution" log/spider/grpo/step15/*.log
grep -i "greedy" log/bird/grpo/step15/*.log

# Verify log file paths in script
python tools/extract_results_generic.py --model qwen3B --algo grpo --step step15 --verbose
```

## 📚 Related Documentation

- **[../doc/EVALUATION_GUIDE.md](../../doc/EVALUATION_GUIDE.md)** - Complete evaluation guide
- **[../script/README.md](../script/README.md)** - Evaluation scripts organization
- **[../README.md](../README.md)** - Eval directory overview

## 🔄 Workflow Integration

### Complete Evaluation + Extraction Pipeline

```bash
#!/bin/bash
# complete_eval_pipeline.sh

MODEL="qwen7B"
ALGO="grpo"
STEP="step30"

echo "Step 1: Run evaluation..."
bash script/${MODEL}/eval_bird-${MODEL}-${ALGO}-${STEP}.sh
bash script/${MODEL}/eval_spider-${MODEL}-${ALGO}-${STEP}.sh

echo "Step 2: Extract results..."
python tools/extract_results_generic.py \
    --model ${MODEL} \
    --algo ${ALGO} \
    --step ${STEP}

echo "Step 3: Generate report..."
# Add your report generation logic here

echo "Pipeline complete!"
```

## 📞 Support

For issues with extraction or script generation:
1. Check log files exist and contain expected format
2. Verify paths in extraction scripts
3. Review [EVALUATION_GUIDE.md](../../doc/EVALUATION_GUIDE.md) for evaluation details
4. Check script generation config matches your setup

---

**Total Tools: 7 scripts**
- 4 extraction scripts (checkpoint-specific + generic + metrics)
- 2 generation scripts (optimized + origin)
- Supports all 48 evaluation scripts
