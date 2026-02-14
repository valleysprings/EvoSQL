# TTS²: Test-Time Scaling Text2SQL Generation through RL-Guided Self-Evolution

<div align="center">
<p>
<a href="#"><img src="https://img.shields.io/badge/arXiv-Paper-red?style=for-the-badge&logo=arxiv"/></a>
<a href="#"><img src="https://img.shields.io/badge/GitHub-black?style=for-the-badge&logo=github"/></a>
</p>
</div>

**TTS²** (Test-Time Scaling for Text2SQL) is a framework for improving SQL generation quality through iterative self-evolution at inference time. It combines RL-trained models with multi-round self-refinement strategies to achieve state-of-the-art results on Spider and BIRD benchmarks.

## Paradigm for current Inference-time Text2SQL

<div align="center">
<img src="images/paradigm.png" alt="Scaling Methods Comparison" width="800"/>
<p><em>(A) CoT: one-shot reasoning and SQL. (B) Self-Consistency: sample many candidates and select by majority/critic. (C) Self-Refine: iteratively critique and revise a single candidate. (D) Recursive Self-Aggregation: evolve a population by aggregating candidates across generations, then vote. (E) Self-Evolve (ours): multi-round population evolution with contextualized memory (store/load), where a critic provides reusable diagnoses and an aggregator performs targeted updates, followed by best-of-$N$ selection.</em></p>
</div>

## Pipeline Architecture

The adaptive lineage-based pipeline:

<div align="center">
<img src="images/pipeline-lineage.png" alt="Adaptive Lineage Pipeline" width="800"/>
<p><em>Given the question and schema, TTS² initializes the system with multiple role-based groups to generate SQL in parallel, followed by a two-stage verifier (execution signals + LLM judging) that outputs scores, diagnoses, and a clause-level mutation target. Candidates are stored in a candidate pool and retrieved based on a time-aware group-specific softmax for the next round, and the final answer is selected via best-of-$N$ from the scored pool.</em></p>
</div>

Key Features: 

- **Test-Time Scaling**: Iteratively improve SQL quality through $K$ rollouts, $M$ candiates aggregation, and maximal $T$ iterations
- **Adaptive Recursive Self-Aggregation**: From simple majority voting to experience-guided mutation
- **Multiple Evolution Strategies**: Iteration (Markovian), Lineage (Critic-guided)
- **RL-driven Co-FT**: Alternating tuning generator and critic to stablize and contribute performance gain in Text2SQL task.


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

# Lineage (Recommended)
VERSION=lineage bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# Lineage with experience mode (adaptive routing + auxiliary SQL)
VERSION=adaptive bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# With sample limit (for quick testing)
VERSION=lineage LIMIT=100 bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```

### Direct Python Usage

```bash
# Lineage method (recommended)
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method lineage \
    --K 16 --M 4 --T 4

# Lineage with experience mode
python src/run.py \
    --model models/qwen3-4b \
    --dataset bird \
    --output results/test \
    --method lineage \
    --use-experience \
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
│   │   ├── structures.py             # Candidate/Problem dataclasses
│   │   ├── early_stop.py             # Early stopping policy (3-level)
│   │   ├── critic.py                 # Critic operator (scoring + target)
│   │   └── generator.py              # Generator operator (SQL generation)
│   ├── memory/                   # Candidate management
│   │   ├── pool.py                   # Pool, candidate + experience pool
│   │   ├── router.py                 # Router (experience mode routing)
│   │   ├── score.py                  # Temporal decay + consistency bonus
│   │   ├── selection.py              # Softmax sampling with annealing
│   │   └── executor.py               # SQL execution
│   ├── variants/                 # Method implementations
│   │   ├── iteration_evolve.py       # Markovian aggregation
│   │   └── lineage_evolve.py         # LLM critic-guided (with optional experience mode)
│   ├── prompt/                   # Prompt templates
│   ├── config/                   # LLM configuration
│   ├── trainer/                  # Detector + Repairer training
│   └── utils/                    # Utilities
│       ├── eval/                     # Evaluation (sql_execution, grid_eval)
│       ├── parser/                   # Parsing (llm, args)
│       ├── preprocess/               # Data loading
│       └── logger/                   # Logging utilities
├── sh/
│   ├── multi_turn/               # Multi-turn experiments
│   │   ├── standard/                 # Standard experiments
│   │   ├── hybrid/                   # Hybrid model experiments
│   │   ├── composition/              # Composition experiments
│   │   ├── critic-data/              # Data generation
│   │   └── critic-train/             # Critic training (star/, rl/)
│   └── single_turn/              # Single-turn experiments
├── data/
│   ├── Spider/                   # Spider dataset
│   └── BIRD/                     # BIRD dataset
└── models/                       # Model checkpoints (symlink)
```

## Self-Evolution Methods

| Feature | Iteration | Lineage (Recommended) | Lineage + Experience |
|---------|-----------|---------|-------------------------------|
| Aggregation | Markovian (per-round) | Lineage | Lineage + Experience |
| Verifier | SQL Execution | Execution + LLM Scoring | Execution + LLM Scoring |
| Skip Easy | No | Yes (Consistency) | Yes (Consistency) |
| Auxiliary SQL | No | No | Yes (Experience accumulation) |
| Difficulty-based Routing | No | No | Yes (Pre-evaluate + Adaptive) |
| Flag | `--method iteration` | `--method lineage` | `--method lineage --use-experience` |

See `src/variants/README.md` for detailed analyses of the proposed methods.

## Datasets

- **Spider**: Cross-domain text-to-SQL benchmark (dev/test splits).
- **BIRD**: Large-scale benchmark with complex queries.
- **Syn-SQL**: 2.5M large synthetic SQL queries generated to train both generator and queries.

## Citation

```bibtex
@misc{zhou2025tts2_repo,
  title={TTS²: Test-Time Scaling Text2SQL Generation through RL-Guided Self-Evolution},
  author={Jiawei Zhou, Chaojian Shi},
  year={2026},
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
