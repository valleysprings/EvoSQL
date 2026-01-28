# TTS²: Test-Time Scaling Text2SQL Generation through RL-Guided Self-Evolution

<div align="center">
<p>
<a href="#"><img src="https://img.shields.io/badge/arXiv-Paper-red?style=for-the-badge&logo=arxiv"/></a>
<a href="#"><img src="https://img.shields.io/badge/GitHub-black?style=for-the-badge&logo=github"/></a>
</p>
</div>

**TTS²** (Test-Time Scaling for Text2SQL) is a framework for improving SQL generation quality through iterative self-evolution at inference time. It combines RL-trained models with multi-round self-refinement strategies to achieve state-of-the-art results on Spider and BIRD benchmarks.

## Scaling Comparison

From simple majority voting and self-refinement to adaptive recursive self-aggregation with experience accumulation:

<div align="center">
<img src="images/comp.png" alt="Scaling Methods Comparison" width="800"/>
</div>

## Pipeline Architecture

The adaptive lineage-based pipeline with experience pool and difficulty-based routing:

<div align="center">
<img src="images/pipeline.png" alt="Adaptive Lineage Pipeline" width="800"/>
</div>

## Key Features

- **Test-Time Scaling**: Iteratively improve SQL quality through K rollouts, M-sample aggregation, and T iterations
- **Adaptive Recursive Self-Aggregation**: From simple majority voting to experience-guided mutation
- **Multiple Evolution Strategies**: Iteration (Markovian), Lineage (Critic-guided), and Lineage Adaptive (Recommended)
- **RL-Trained Detection Module**: Train mutation target detector using SFT + STaR + GRPO
- **Production Ready**: Comprehensive shell scripts, checkpointing, and multi-GPU support

## Installation

```bash
# Clone repository
git clone https://github.com/your-repo/TTS2.git
cd TTS2

# Create and activate conda environment
conda create -n tts2 python=3.10 -y
conda activate tts2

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
# Environment setup
export PYTHONPATH="$PWD/src:$PYTHONPATH"

# Lineage Adaptive (Recommended)
VERSION=adaptive bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# Lineage (Standard)
VERSION=lineage bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# With sample limit (for quick testing)
VERSION=adaptive LIMIT=100 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```

### Direct Python Usage

```bash
# Lineage Adaptive method (recommended)
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method lineage \
    --K 16 --M 4 --T 4

# Iteration method
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method iteration \
    --K 16 --M 4 --T 4
```

## Project Structure

```
TTS2/
├── src/
│   ├── run.py                    # Main entry point
│   ├── base/                     # Base components
│   │   ├── base_evolve.py            # BaseSelfEvolve class
│   │   ├── early_stop.py             # Early stopping policy (3-level)
│   │   └── batched_evolve_pipeline.py # Mini-batch pipeline
│   ├── memory/                   # Candidate management
│   │   ├── pool.py                   # ProblemState, candidate + experience pool
│   │   ├── score.py                  # Temporal decay + consistency bonus
│   │   ├── selection.py              # Softmax sampling with annealing
│   │   └── executor.py               # SQL execution
│   ├── op/                       # Operators
│   │   ├── critic_operator.py        # Critic calls
│   │   ├── critic_adaptive_operator.py # Adaptive critic (parallel score+decide)
│   │   └── generator_operator.py     # Generator calls
│   ├── variants/                 # Method implementations
│   │   ├── iteration_evolve.py       # Markovian aggregation
│   │   ├── lineage_evolve.py         # LLM critic-guided
│   │   └── lineage_evolve_adaptive.py # Adaptive critic-guided (recommended)
│   ├── prompt/                   # Prompt templates
│   ├── config/                   # LLM configuration
│   ├── rewards/                  # Reward functions
│   ├── trainer/                  # Detector + Repairer training
│   └── utils/                    # Utilities
│       ├── eval/                     # Evaluation (sql_execution, grid_eval)
│       ├── parser/                   # Parsing (llm, args)
│       ├── preprocess/               # Data loading
│       └── logger/                   # Logging utilities
│
├── sh/
│   ├── multi_turn/               # Multi-turn experiments
│   │   ├── standard/                 # Standard experiments
│   │   ├── hybrid/                   # Hybrid model experiments
│   │   ├── composition/              # Composition experiments
│   │   ├── critic-data/              # Data generation
│   │   └── critic-train/             # Critic training (star/, rl/)
│   └── single_turn/              # Single-turn experiments
│
├── data/
│   ├── Spider/                   # Spider dataset
│   └── BIRD/                     # BIRD dataset
│
└── models/                       # Model checkpoints (symlink)
```

## Self-Evolution Methods

| Feature | Iteration | Lineage | Lineage Adaptive (Recommended) |
|---------|-----------|---------|-------------------------------|
| Selection | Random / Execution-based | Execution + LLM Verifier | Execution + LLM Verifier |
| Aggregation | Markovian (per-round) | Lineage-aware | Lineage + Experience |
| Verifier | SQL Execution | Execution + LLM Scoring | Parallel Score + Decide |
| Skip Easy | No | Yes (Consistency) | Yes (Consistency) |
| Auxiliary SQL | No | No | Yes (Experience accumulation) |
| Difficulty-based Routing | No | No | Yes (Pre-evaluate + Adaptive) |

### Lineage Algorithm

```
Round 0: Generate K candidates with decomposition prompt
         Extract skeleton from majority consensus
         Check consistency → Route decision

Router:  if consistent → Skip mutation
         else → Enter mutation loop

Round 1+: Detector identifies mutation target (SELECT/JOIN/WHERE/GROUP/...)
          Controlled mutation based on target
          LLM verifier scoring (0-10)
          Select by confidence using softmax (linear annealing)

Final: Majority voting on final candidates
```

### Lineage Adaptive Algorithm (Recommended)

```
Round 0: Pre-evaluate difficulty → Decide auxiliary groups
         Generate K candidates (some groups generate auxiliary SQL)
         Execute all SQLs
         Store: Solutions → pool.candidates, Auxiliary → pool.experience

Round 1+: Parallel Score + Decide (single vLLM call)
          - Score all candidates + experience (usefulness)
          - Decide next round strategy (which groups generate auxiliary)
          Softmax sampling (candidates) + Top-K (experience)
          Mutation with accumulated experience context

Final: Greedy top-M selection (Best-of-N to be implemented)

Key Features:
- Critic FIRST evaluates difficulty and decides generation strategy
- Experience accumulates across rounds and distributes to all groups
- Parallel Score + Decide reduces vLLM calls
- Temporal decay (gamma^Δt) + Consistency bonus for scoring
- Linear annealing for exploration-exploitation tradeoff
```

## Score Computation

The confidence score combines multiple components:

```python
# 1. Temporal Decay
decayed_score = score × gamma^(current_iter - timestamp)

# 2. Consistency Bonus
bonus = weight × 10 × (count_same_result / total_valid)
# Max bonus = 0.6 × 10 × 1.0 = +5 points

# 3. Final Confidence
final_confidence = mean(decayed_scores) + consistency_bonus

# 4. Softmax Annealing (Exploration → Exploitation)
decay_factor = 10.0 → 2.5  (linear)
prob_i = exp((conf_i + 0.1) / decay_factor) / Σ exp(...)
```

## Early Stopping (3-Level)

| Level | Trigger | Action |
|-------|---------|--------|
| **Level 1: Candidate** | confidence ≥ 10 or target=NONE | Stop mutation (keep in pool) |
| **Level 2: Problem** | High-conf ≥ 50% and consistent ≥ 50% | Stop this problem |
| **Level 3: Global** | Active problems < 10% | Terminate evolution |

## Parameters

### Core Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Generator model path | (required) |
| `--critic-model` | Separate critic model | None |
| `--dataset` | spider-dev / spider-test / bird / synsql | spider-dev |
| `--method` | iteration / lineage | lineage |
| `--output` | Output directory | (required) |

### Self-Evolve Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--K` | Rollouts per iteration | 8 |
| `--M` | Samples for aggregation | 4 |
| `--M-list` | Multi-M mode ("1,2,4") | None |
| `--T` | Total iterations | 5 |
| `--temperature` | Sampling temperature | 1.0 |
| `--gamma` | Temporal decay factor | 0.9 |
| `--consistency-weight` | Consistency bonus weight | 0.6 |

### Shell Script Parameters

Use `VERSION=lineage` or `VERSION=adaptive` to switch methods:

```bash
# Standard Lineage
VERSION=lineage bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# Lineage Adaptive (Recommended)
VERSION=adaptive bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```

## Training Detection Module

The detection module identifies which SQL clause needs mutation. Training uses: **Data Preparation → STaR → RL (GRPO)**.

```bash
# Stage 1: Generate critic training data
MODEL=qwen3-4b bash sh/multi_turn/critic-data/critic_data_gen.sh

# Stage 2: STaR Training
bash sh/multi_turn/critic-train/star/qwen3-4b.sh

# Stage 3: RL Training (optional)
bash sh/multi_turn/critic-train/rl/qwen3-4b.sh

# Use trained critic
VERSION=lineage CRITIC_MODEL=models/critic/qwen3-4b-merged \
    bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```

## Datasets

- **Spider**: Cross-domain text-to-SQL benchmark (dev/test splits)
- **BIRD**: Large-scale benchmark with complex queries

## Citation

```bibtex
@misc{zhou2025tts2_repo,
  title={TTS²: Test-Time Scaling Text2SQL Generation through RL-Guided Self-Evolution},
  author={Jiawei Zhou},
  year={2025},
  howpublished={\url{https://github.com/valleysprings/TTS2}}
}
```

## Acknowledgments

- [OmniSQL](https://github.com/RUCKBReasoning/OmniSQL) for SQL evaluation
- [SQL-R1](https://github.com/DataArcTech/SQL-R1) for initial inspiration of Text2SQL
- [RSA](https://github.com/HyperPotatoNeo/RSA) for initial inspiration of Self-Evolve
- [VeRL](https://github.com/volcengine/verl) for RL training framework
- [vLLM](https://github.com/vllm-project/vllm) for efficient inference
- [LlamaFactory](https://github.com/hiyouga/LLaMA-Factory) for SFT training

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
