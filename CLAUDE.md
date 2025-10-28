# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**SQL-R1** is a Natural Language to SQL (NL2SQL) reasoning model trained using Reinforcement Learning algorithms. It achieves 88.6% execution accuracy on Spider and 67.1% on BIRD benchmarks. The project implements multiple RL algorithms (GRPO, DRGRPO, DAPO) using the VERL framework.

Key features:
- Reinforcement learning for NL2SQL with custom reward functions
- Multi-algorithm support: GRPO, DRGRPO (Direct Reward GRPO), and DAPO (Direct Alignment from Preferences)
- VLLM-based inference with tensor parallelism and data parallelism modes
- Custom reward computation using SQL execution validation
- Support for multiple model sizes (3B, 7B, 14B parameters)

## Environment Setup

### Prerequisites
- Python 3.9+
- CUDA 12.0+ (required for verl and vllm)
- GPUs: 8×80GB for training, 2×40GB for inference

### Installation Commands

```bash
# Install PyTorch with CUDA
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# Install VLLM and dependencies
pip install vllm==0.6.3 ray
pip install flash-attn --no-build-isolation

# Install verl framework (editable mode)
pip install -e .

# Install additional dependencies
pip install wandb IPython matplotlib sqlparse func_timeout nltk ijson
```

### CUDA Environment Configuration
Training scripts require specific CUDA environment variables to avoid conflicts:
```bash
export CUDA_HOME=/usr/local/cuda-12.8
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_CUDA_SYMMETRIC_MEMORY=0
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export NCCL_P2P_LEVEL=NVL
export NCCL_IB_DISABLE=1  # Disable InfiniBand if problematic
```

## Training

### Algorithm Selection

**Recommended order for new users:**
1. **DAPO** (most stable, easiest to tune, highest sample efficiency)
2. **DRGRPO** (faster convergence, requires accurate rewards)
3. **GRPO** (classic baseline with KL constraints)

See `doc/ALGORITHM_COMPARISON.md` for detailed algorithm comparison.

### Training Commands

```bash
# DAPO (recommended first choice)
bash sh/train_8gpu_qwen3B_dapo.sh
bash sh/train_8gpu_qwen7B_dapo.sh
bash sh/train_8gpu_omni7B_dapo.sh

# DRGRPO (Direct Reward GRPO)
bash sh/train_8gpu_qwen3B_dr.sh
bash sh/train_8gpu_qwen7B_dr.sh
bash sh/train_8gpu_omni7B_dr.sh

# GRPO (classic with KL loss)
bash sh/train_8gpu_qwen3B_rl.sh
bash sh/train_8gpu_qwen7B_rl.sh
bash sh/train_8gpu_omni7B_rl.sh
```

### Training Configuration

All training scripts follow this pattern:
- Main trainer: `python -m verl.trainer.main_ppo` (despite the name, handles GRPO/DRGRPO/DAPO)
- Config via Hydra command-line overrides
- Logs organized by model/algorithm: `logs/training/<MODEL_ENV>/<ALGO>_<timestamp>.log`
- Checkpoints saved to: `checkpoints/<EXPERIMENT_NAME>/`
- Metrics logged to: `logs/metrics/<EXPERIMENT_NAME>/<timestamp>.jsonl`
- Reward details: `logs/reward_details/<MODEL_ENV>/<ALGO>/<EXPERIMENT_NAME>/`

### Key Training Parameters

**Batch sizing:**
- `data.train_batch_size=1024` - Total samples per iteration
- `actor_rollout_ref.actor.ppo_mini_batch_size=256` - Mini-batch for optimizer steps
- `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16` (3B) or `8` (7B) - Per-GPU micro-batch

**Learning rates:**
- GRPO/DRGRPO: `2e-6`
- DAPO: `3e-6` (can use higher LR due to stable gradients)

**Rollout settings:**
- `actor_rollout_ref.rollout.n=8` - Number of candidate responses
- `actor_rollout_ref.rollout.temperature=1.1`
- `actor_rollout_ref.rollout.gpu_memory_utilization=0.6`

**Resume training:**
Set `RESUME_CKPT` variable in training scripts to checkpoint path.

### Monitoring Training

```bash
# Main training log
tail -f logs/training/<MODEL_ENV>/<ALGO>_<timestamp>.log

# Reward computation details
tail -f logs/reward_details/<MODEL_ENV>/<ALGO>/<EXPERIMENT_NAME>/reward_log_*.jsonl

# Training metrics (file logger output)
tail -f logs/metrics/<EXPERIMENT_NAME>/*.jsonl

# Check GPU usage
nvidia-smi -l 1
```

## Inference

### Inference Modes

1. **Data Parallel (DP)** - Recommended for faster inference
   - Each GPU loads full model, processes different data
   - Better for models that fit on single GPU (7B recommended)
   - Scripts: `sh/qwen7b_inference.sh`, etc.

2. **Tensor Parallel (TP)** - For larger models
   - Model split across GPUs
   - Scripts: `sh/qwen_grpo_3b_inference.sh`, etc.

### Inference Commands

```bash
# Data parallel inference (faster, recommended)
bash sh/qwen7b_inference.sh
bash sh/qwen3b_inference.sh
bash sh/omni7b_inference.sh

# Trained model inference
bash sh/qwen_grpo_7b_inference.sh    # GRPO trained
bash sh/qwen_drgrpo_7b_inference.sh  # DRGRPO trained
bash sh/sqlr17b_inference.sh         # SQL-R1 7B
bash sh/sqlr13b_inference.sh         # SQL-R1 3B
```

### Configuring Inference Scripts

Key variables to modify:
```bash
MODEL_ENV=models/Qwen2.5-Coder-7B-Instruct  # Model path
DATASET=spider  # or 'bird'
MODE=test       # 'dev' or 'test' (only spider has test)
NUM_GPUS=4      # Number of GPUs for data parallel
TEMPERATURE=0.8
N=16            # Number of generations per prompt
```

Output files saved to: `results/<dataset><mode>-dp-<model>-generated_sql.json`

### Monitoring Inference

```bash
# Follow inference log
tail -f logs/<dataset>-<mode>-dp-<timestamp>.log

# Check process status
ps aux | grep inference
```

## Evaluation

### Spider Evaluation

```bash
# Post-process and evaluate Spider dev set
python src/evaluation_spider_post.py \
    --input_file results/spiderdev-dp-<model>-generated_sql.json \
    --output_file results/spiderdev-processed.json \
    --database_path data/Spider/database

# Post-process and evaluate Spider test set
python src/evaluation_spider_post.py \
    --input_file results/spidertest-dp-<model>-generated_sql.json \
    --output_file results/spidertest-processed.json \
    --database_path data/Spider/test_database
```

### BIRD Evaluation

```bash
# Post-process BIRD dev set
python src/evaluation_bird_post.py \
    --input_file results/birddev-dp-<model>-generated_sql.json \
    --output_file results/birddev-processed.json \
    --database_path data/BIRD/database
```

Evaluation uses execution-based accuracy (comparing query results on databases).

## Architecture

### Core Components

**1. Training Pipeline (`verl/` framework)**
- `verl/verl/trainer/main_ppo.py` - Main training entry point (handles all RL algorithms)
- `verl/verl/trainer/ppo/ray_trainer.py` - Ray-based distributed training
- `verl/verl/trainer/ppo/core_algos.py` - Algorithm implementations (GRPO, DRGRPO)
- `verl/recipe/dapo/` - DAPO-specific implementation
- Actor-Rollout-Ref architecture: policy model (actor), rollout generation (vLLM), reference model

**2. Reward Function (`rewards/`)**
- `rewards/sql.py` - Custom reward computation function
  - `compute_score()` - Entry point called by verl framework
  - Extracts SQL from model output (supports XML `<answer>` tags and plain SQL blocks)
  - Validates SQL syntax and executes against database
  - Returns execution match score (0.0 to 1.0)
  - Supports multiprocessing for parallel reward computation
- `rewards/exec_eval.py` - Execution-based evaluation logic
- `rewards/parse.py` - SQL parsing utilities

**Important:** The reward function extracts SQL from two formats:
- XML format: `<think>...</think><answer>SELECT...</answer>`
- Plain format: SQL in ` ```sql ... ``` ` code blocks

**3. Inference (`src/`)**
- `src/inference.py` - Standard vLLM inference (tensor parallel)
- `src/inference_dp.py` - Data parallel inference for speed
- `src/utils/prepare_input_seq.py` - Input prompt construction
  - Loads database schema (DDL statements)
  - Samples table values for context
  - Constructs prompts with question + schema + examples

**4. Evaluation (`src/evaluations/`)**
- `src/evaluation_spider.py` - Spider benchmark evaluation
- `src/evaluation_spider_post.py` - Spider post-processing and scoring
- `src/evaluation_bird_post.py` - BIRD post-processing
- `src/evaluations/spider1_evaluations/` - Official Spider evaluation code
- `src/evaluations/bird_evaluations/` - Official BIRD evaluation code

### Data Flow

1. **Training:**
   ```
   Parquet data → DataLoader → Actor model → vLLM rollout →
   Generate responses → Reward function (SQL execution) →
   Compute advantages → Policy gradient update
   ```

2. **Inference:**
   ```
   Input JSON → Prepare prompts (schema + question) →
   vLLM generation → Parse SQL from response →
   Save to output JSON
   ```

3. **Evaluation:**
   ```
   Generated SQL JSON → Parse responses →
   Execute on database → Compare results →
   Compute accuracy metrics
   ```

### Key Design Patterns

**Multiprocessing in inference:**
- `src/inference.py` sets `multiprocessing.set_start_method('spawn', force=True)` at module level
- Required to avoid CUDA initialization conflicts with vLLM

**Reward computation:**
- Reward function loaded dynamically via path: `custom_reward_function.path=rewards/sql.py`
- Function name specified: `custom_reward_function.name=compute_score`
- Supports parallel execution via `reward_model.reward_manager=prime` or `dapo`

**VLLM configuration:**
- Tensor parallel: splits model across GPUs (for large models)
- Data parallel: full model per GPU, different data (faster when model fits)
- Attention backend: Uses XFORMERS (`VLLM_ATTENTION_BACKEND=XFORMERS`)

## Data Organization

### Directory Structure
```
data/
├── train.parquet          # Training data (place in root for scripts)
├── test.parquet           # Validation data
├── Spider/
│   ├── dev.json          # Spider dev set
│   ├── test.json         # Spider test set
│   ├── database/         # Dev databases
│   ├── test_database/    # Test databases
│   ├── spiderdev_db_id2sampled_db_values.json
│   └── spiderdev_db_id2db_info.json
└── BIRD/
    ├── dev.json
    ├── database/
    ├── bird_db_id2sampled_db_values.json
    └── bird_db_id2db_info.json
```

### Data Format

**Training data (Parquet):**
- Must contain prompt/question column for input
- Training generates multiple responses and computes rewards

**Inference input (JSON):**
```json
[
  {
    "question": "How many singers do we have?",
    "db_id": "concert_singer",
    "evidence": ""
  }
]
```

**Inference output (JSON):**
```json
[
  {
    "question": "...",
    "db_id": "...",
    "generated_sqls": ["SELECT COUNT(*) FROM singer", ...],
    "best_sql": "SELECT COUNT(*) FROM singer"
  }
]
```

## Common Tasks

### Change Model for Training
Edit training script variables:
```bash
MODEL_ENV=Qwen2.5-Coder-7B-Instruct  # Model name
MODEL_PATH=models/$MODEL_ENV          # Full path
```

### Adjust GPU Memory Usage
If OOM errors occur:
```bash
# Reduce micro batch size
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8  # was 16

# Reduce vLLM memory utilization
actor_rollout_ref.rollout.gpu_memory_utilization=0.4  # was 0.6

# Reduce rollout batch size
actor_rollout_ref.rollout.log_prob_micro_batch_size=32  # was 48
```

### Debug Reward Function
Reward details logged to: `logs/reward_details/<MODEL>/<ALGO>/<EXPERIMENT>/reward_log_*.jsonl`

Each entry contains:
- `sample_id`: Unique sample identifier
- `question`: Input question
- `response`: Model generated response
- `extracted_sql`: Parsed SQL query
- `execution_result`: Database execution outcome
- `reward`: Final reward score

### Run Single Test
```bash
# Test reward function manually
python -c "
import sys
sys.path.insert(0, 'rewards')
from sql import compute_score
# Test with sample data
"
```

### Change Number of Training Epochs
Edit in training script:
```bash
trainer.total_epochs=30  # Default, adjust as needed
```

### Change Checkpoint Save Frequency
```bash
trainer.save_freq=15     # Save every N epochs
trainer.test_freq=100    # Run validation every N steps
```

## Algorithm-Specific Notes

### DAPO Configuration
- Uses `reward_model.reward_manager=dapo`
- Requires `data.gen_batch_size=1024` (candidate generation batch)
- Does NOT use `algorithm.adv_estimator` (no advantage estimation needed)
- Can use higher learning rate (3e-6) due to stable ranking-based gradients
- Best for: first-time users, noisy rewards, high sample efficiency

### DRGRPO Configuration
- Uses `algorithm.adv_estimator=grpo`
- Sets `algorithm.norm_adv_by_std_in_grpo=False` (disable standardization)
- Sets `actor_rollout_ref.actor.loss_agg_mode="seq-mean-token-sum-norm"`
- No KL loss: `actor_rollout_ref.actor.use_kl_loss=False`
- Best for: fast convergence, accurate reward signals

### GRPO Configuration
- Uses `algorithm.adv_estimator=grpo`
- Enables KL loss: `actor_rollout_ref.actor.use_kl_loss=True`
- KL coefficients: `actor_rollout_ref.actor.kl_loss_coef=0.001`, `algorithm.kl_ctrl.kl_coef=0.001`
- Best for: stable training, preventing drift from reference model

## Troubleshooting

### Training hangs at startup
- Check CUDA environment variables are set correctly
- Verify all GPUs are visible: `echo $CUDA_VISIBLE_DEVICES`
- Check Ray cluster initialization in logs

### VLLM errors during rollout
- Ensure `VLLM_WORKER_MULTIPROC_METHOD=spawn` is set
- Check GPU memory availability
- Reduce `gpu_memory_utilization` if needed

### Reward computation fails
- Check database files exist at specified paths
- Verify SQL extraction regex patterns in `rewards/sql.py`
- Review reward detail logs for parsing errors

### Inference produces no SQL
- Check model output format matches extraction patterns
- Verify tokenizer and model are compatible
- Review temperature and sampling parameters

### Evaluation scripts fail
- Ensure database paths are correct
- Check generated SQL file format matches expected structure
- Verify evaluation dependencies (nltk, func_timeout) are installed

## Important Files Reference

- `sh/train_8gpu_qwen7B_dapo.sh` - Example DAPO training configuration
- `rewards/sql.py:44-90` - SQL extraction logic from model responses
- `src/utils/prepare_input_seq.py:30-60` - Database schema extraction
- `verl/verl/trainer/ppo/ray_trainer.py` - Main training loop
- `doc/ALGORITHM_COMPARISON.md` - Comprehensive algorithm comparison
- `doc/QUICK_START_DAPO.md` - DAPO quick start guide

## Model Output Format

Models should generate responses in one of these formats:

**Format 1 (XML with reasoning):**
```xml
<think>
Reasoning steps...
</think>
<answer>
SELECT * FROM table_name WHERE condition
</answer>
```

**Format 2 (Code block):**
```markdown
```sql
SELECT * FROM table_name WHERE condition
` ``
```

The reward function in `rewards/sql.py` handles both formats automatically.
