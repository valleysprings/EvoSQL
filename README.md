# TTS²: Test-Time Scaling Text2SQL Generation through RL-Guided Self-Evolution

<div align="center">
<p>
<a href="#"><img src="https://img.shields.io/badge/arXiv-Paper-red?style=for-the-badge&logo=arxiv"/></a>
<a href="#"><img src="https://img.shields.io/badge/GitHub-black?style=for-the-badge&logo=github"/></a>
</p>
</div>

**TTS²** (Test-Time Scaling for Text2SQL) is a framework for improving SQL generation quality through iterative self-evolution at inference time. It combines RL-trained models with multi-round self-refinement strategies to achieve state-of-the-art results on Spider and BIRD benchmarks.

<div align="center">
<img src="images/pipeline.png" alt="TTS² Pipeline" width="800"/>
</div>

## Key Features

- **Test-Time Scaling**: Iteratively improve SQL quality through K rollouts, M-sample aggregation, and T iterations
- **Multiple Evolution Strategies**: V1 (RSA baseline), V2 (Execution-based), V3 (Skeleton-constrained with LLM verifier)
- **RL-Trained Detection Module**: Train mutation target detector using SFT + STaR + GRPO
- **SQL Repair Pipeline**: Detector and Repairer modules for targeted SQL error correction
- **Production Ready**: Comprehensive shell scripts, checkpointing, and multi-GPU support

## Installation

```bash
# Clone repository
git clone https://github.com/your-repo/TTS2.git
cd TTS2

# Install dependencies
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.6.3 ray flash-attn --no-build-isolation
pip install -e .
pip install wandb IPython matplotlib sqlparse func_timeout nltk ijson

# For SFT training (LlamaFactory)
pip install llamafactory trl peft

# For RL training (veRL 0.6.0 recipe)
pip install verl==0.6.0
```

## Quick Start

### Test-Time Scaling (Self-Evolve)

```bash
# BIRD dataset - origin model (V3 method)
VERSION=v3 bash sh/multi-turn/standard/bird/origin/qwen3-4b.sh

# Spider dataset - DAPO trained model
VERSION=v3 bash sh/multi-turn/standard/spider-dev/dapo/qwen3-4b.sh

# With sample limit (for quick testing)
VERSION=v3 LIMIT=100 bash sh/multi-turn/standard/bird/origin/qwen3-4b.sh

# Full composition pipeline (multiple models)
bash sh/multi-turn/composition/bird/origin/run_all.sh
```

### Available Scripts

```
sh/multi-turn/standard/
├── bird/
│   ├── origin/           # Base models
│   │   ├── qwen3-4b.sh
│   │   ├── qwen3-30b.sh
│   │   ├── qwen3b.sh
│   │   └── qwen7b.sh
│   ├── dapo/             # DAPO trained
│   ├── drgrpo/           # DRGRPO trained
│   └── grpo/             # GRPO trained
├── spider-dev/
└── spider-test/
```

## Project Structure

```
TTS2/
├── src/
│   ├── self-evolve/           # Core self-evolution framework
│   │   ├── run_sql_self_evolve.py     # Main entry point
│   │   ├── variants/                   # V1, V2, V3 implementations
│   │   │   ├── v1_rsa.py              # Random Sample Aggregation
│   │   │   ├── v2_execution.py        # Execution-based Selection
│   │   │   └── v3_skeleton.py         # Skeleton + LLM Verifier
│   │   └── base/                       # Shared utilities
│   │
│   ├── sql-repair/            # SQL repair pipeline
│   │   ├── detector/          # Mutation target detection
│   │   │   ├── build_critic_data.py   # Extract training data
│   │   │   ├── prepare_data.py        # Format for SFT/RL
│   │   │   ├── train_star.py          # STaR training loop
│   │   │   └── merge_lora.py          # Merge LoRA weights
│   │   └── repairer/          # Targeted repair generation
│   │
│   ├── prompt/                # Prompt templates (v1, v2, v3)
│   ├── rewards/               # Reward functions
│   │   ├── sql.py             # SQL execution reward
│   │   └── critic.py          # Critic reward for RL
│   ├── eval/                  # Evaluation scripts
│   └── utils/                 # Utilities (parser, extraction)
│
├── configs/                   # Training configurations
│   ├── llamafactory/          # SFT configs (LlamaFactory)
│   │   ├── qwen3-4b_sft.yaml
│   │   ├── qwen3-30b_sft.yaml
│   │   └── ds_z2_config.json  # DeepSpeed ZeRO-2
│   └── verl/                  # RL configs (veRL 0.6.0)
│       ├── critic_grpo_qwen3-4b.yaml
│       └── critic_grpo_qwen3-30b.yaml
│
├── sh/
│   ├── multi-turn/            # Test-time scaling scripts
│   │   ├── standard/          # Standard experiments
│   │   ├── composition/       # Multi-stage pipelines
│   │   ├── critic-data/       # Data generation scripts
│   │   └── critic-train/      # Critic training scripts
│   ├── one-pass/              # Single-pass inference
│   └── training/              # RL training scripts (veRL)
│
├── data/
│   ├── Spider/                # Spider dataset
│   ├── BIRD/                  # BIRD dataset
│   └── critic-train/          # Critic training data
│
└── models/                    # Model checkpoints (symlink)
```

## Self-Evolution Methods

### Method Comparison

| Feature | V1 (RSA) | V2 (Execution) | V3 (Skeleton) |
|---------|----------|----------------|---------------|
| Selection | Random Sample | Execution-based | Confidence Score |
| Skeleton | No | No | Yes |
| Verifier | No | SQL Exec | LLM Verifier |
| Skip Easy | No | No | Yes (Consistency) |
| Mutation Target | N/A | N/A | Detector Module |
| Quality | Low | Medium | **High** |

### V3 Algorithm (Recommended)

```
Round 0: Generate K candidates with decomposition prompt
         Extract skeleton from majority consensus
         Check consistency → Route decision

Router:  if consistent → Skip mutation, use majority voting
         else → Enter mutation loop

Round 1+: Detector identifies mutation target (SELECT/JOIN/WHERE/GROUP/...)
          Controlled mutation based on target
          LLM verifier scoring (1-10)
          Select top M by confidence

Final: Majority voting on final candidates
```

## Parameters

### Basic Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Generator model path | (required) |
| `--critic-model` | Separate critic/detector model | None (use --model) |
| `--dataset` | Dataset: spider-dev/spider-test/bird/synsql | spider-dev |
| `--output` | Output directory | (required) |
| `--method` | Evolution method: v1/v2/v3 | v3 |

### Self-Evolve Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--K` | Rollouts per iteration | 8 |
| `--final-K` | Rollouts for final iteration | K |
| `--M` | Samples for aggregation | 4 |
| `--M-list` | Multi-M mode ("1,2,4") | None |
| `--T` | Total iterations | 5 |
| `--context-window` | Context window: 1=Markovian, -1=full | 1 |

### Generation Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--temperature` | Sampling temperature | 1.0 |
| `--first-round-temperature` | Temperature for round 0 | same as --temperature |
| `--max-tokens` | Max generation tokens | 2048 |

### V3 Method Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--consistency-threshold` | Skip threshold (0-1) | 0.6 |
| `--use-verifier / --no-verifier` | Enable LLM verifier | True |
| `--no-skip-consistent` | Force mutation for all | False |
| `--only-mutate-valid` | Only mutate valid SQL | True |
| `--force-mutation` | Force mutation when NONE | False |
| `--rollout-multiplier` | Over-generate when low valid | 1 |

### Model Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--tp-size` | Tensor parallel size | 4 |
| `--dtype` | Model dtype | bfloat16 |
| `--seed` | Random seed | 1234 |

### Data Sharding (for parallel execution)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--shard-id` | Shard ID (0-indexed) | None |
| `--num-shards` | Total number of shards | None |
| `--limit` | Limit number of samples | None |

## Training Detection Module

The detection module identifies which SQL clause needs mutation (SELECT, JOIN, WHERE, GROUP_BY, etc.). Training uses a multi-stage approach: Data Preparation → STaR → RL (GRPO).

### Stage 1: Data Preparation

```bash
# Generate critic training data from checkpoints
MODEL=qwen3-4b bash sh/multi-turn/critic-data/critic_data_gen.sh

# For qwen3-30b
MODEL=qwen3-30b bash sh/multi-turn/critic-data/critic_data_gen.sh
```

### Stage 2: STaR Training (Self-Taught Reasoner)

STaR training includes rationalization generation, rejection sampling, and SFT in one loop:

```bash
# Train qwen3-4b critic
bash sh/multi-turn/critic-train/star/qwen3-4b.sh

# Train qwen3-30b critic
bash sh/multi-turn/critic-train/star/qwen3-30b.sh

# With custom rounds
NUM_ROUNDS=5 bash sh/multi-turn/critic-train/star/qwen3-4b.sh
```

**STaR Training Flow:**
```
critic_training.jsonl
         ↓
    Round 1:
    ├─ Generate rationalization (LLM compares pred vs gold SQL)
    ├─ Rejection sampling (keep correct target predictions)
    ├─ SFT training (LlamaFactory LoRA)
    └─ Merge LoRA → Next round model
         ↓
    Round 2...N
         ↓
models/critic/qwen3-4b-star/
```

### Stage 3: RL Training (Optional, GRPO)

Further optimize with GRPO after STaR:

```bash
# RL training with veRL (GRPO)
bash sh/multi-turn/critic-train/rl/qwen3-4b.sh
bash sh/multi-turn/critic-train/rl/qwen3-30b.sh
```

### Stage 4: Merge LoRA Weights

```bash
# Merge LoRA adapter into base model
bash sh/multi-turn/critic-train/merge_lora.sh qwen3-4b
bash sh/multi-turn/critic-train/merge_lora.sh qwen3-30b

# Merge specific checkpoint
bash sh/multi-turn/critic-train/merge_lora.sh qwen3-4b checkpoint-432
```

### Using Trained Critic

```bash
# Use merged critic model for test-time scaling
VERSION=v3 CRITIC_MODEL=models/critic/qwen3-4b-merged \
    bash sh/multi-turn/standard/bird/origin/qwen3-4b.sh
```

### Training Configuration

| Config | 4B Model | 30B Model |
|--------|----------|-----------|
| TP (generation) | 2 | 8 |
| Gen batch size | 128 | 64 |
| Train batch size | 4 | 2 |
| Grad accumulation | 4 | 8 |
| LoRA rank | 64 | 64 |
| STaR rounds | 3 | 3 |

**Config Files:**
- SFT: `configs/llamafactory/qwen3-4b_sft.yaml`
- RL: `configs/verl/critic_grpo_qwen3-4b.yaml`
- DeepSpeed: `configs/llamafactory/ds_z2_config.json`

## Datasets

- **Spider**: Cross-domain text-to-SQL benchmark (dev/test splits)
- **BIRD**: Large-scale benchmark with complex queries

## Roadmap

Baseline comparisons for ACL submission:

### Prompt-based Methods
- [ ] **DIN-SQL** - Decomposed In-Context Learning
- [ ] **DAIL-SQL** - Demonstration-Aware In-Context Learning

### Multi-Agent Methods
- [ ] **MAC-SQL** - Multi-Agent Collaboration for Text2SQL

### Recent SOTA
- [ ] **CHESS** - Contextual Harnessing for Efficient SQL Synthesis
- [ ] **PURPLE** - Planning and Understanding with Retrieval for Prompting LLMs

### Self-Correction Baselines
- [ ] **Self-Refine** - Iterative Refinement with Self-Feedback
- [ ] **Self-Debug** - Teaching LLMs to Debug Their Own Code

### Ablation Studies
- [ ] K (rollouts) scaling curve
- [ ] M (aggregation) scaling curve
- [ ] T (iterations) scaling curve
- [ ] V1 vs V2 vs V3 comparison
- [ ] STaR only vs GRPO only vs STaR+GRPO

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

```bibtex
@misc{zhou2025tts2,
  title={TTS²: Test-Time Scaling Text2SQL Generation through RL-Guided Self-Evolution},
  author={Jiawei Zhou},
  year={2025},
  howpublished={\url{https://github.com/your-repo/TTS2}}
}
```

## Acknowledgments

- [OmniSQL](https://github.com/RUCKBReasoning/OmniSQL) for evaluation code
- [vLLM](https://github.com/vllm-project/vllm) for efficient inference
- [VERL](https://github.com/volcengine/verl) for RL training framework
- [LlamaFactory](https://github.com/hiyouga/LLaMA-Factory) for SFT training
