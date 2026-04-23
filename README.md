# TTS²: Test-Time Scaling Text2SQL Generation through Implicit World Modeling

<div align="center">
<p>
<a href="#"><img src="https://img.shields.io/badge/arXiv-Paper-red?style=for-the-badge&logo=arxiv"/></a>
<a href="#"><img src="https://img.shields.io/badge/GitHub-black?style=for-the-badge&logo=github"/></a>
</p>
</div>

**TTS²** (Test-Time Scaling for Text2SQL) is a framework for improving SQL generation quality through multi-round evolution at inference time. It supports both generator-only `self-evolve` and critic-guided `co-evolve`, together with variant-specific SDPO fine-tuning and an experience memory bank that supplies mutation sources for online refinement.

## Paradigm for current Inference-time Text2SQL

<div align="center">
<img src="images/paradigm.png" alt="Scaling Methods Comparison" width="800"/>
<p><em>(A) CoT: one-shot reasoning and SQL. (B) Self-Consistency: sample many candidates and select by majority/critic. (C) Self-Refine: iteratively critique and revise a single candidate. (D) Recursive Self-Aggregation: evolve a population by aggregating candidates across generations, then vote. (E) TTS² (ours): a unified evolution framework that supports both self-evolve and co-evolve, with contextualized memory (store/load), reusable diagnoses, and targeted multi-round updates followed by best-of-$N$ selection.</em></p>
</div>

## Pipeline Architecture

The critic-guided co-evolve pipeline:

<div align="center">
<img src="images/pipeline-co-evolve.png" alt="Co-Evolve Pipeline" width="800"/>
<p><em>Given the question and schema, TTS² initializes the system with multiple role-based groups to generate SQL in parallel, followed by a two-stage verifier (execution signals + LLM judging) that outputs scores, diagnoses, and a clause-level mutation target. Candidates are stored in a candidate pool and retrieved based on a time-aware group-specific softmax for the next round, and the final answer is selected via best-of-$N$ from the scored pool.</em></p>
</div>

Key Features: 

- **Test-Time Scaling**: Improve SQL quality through $K$ rollouts, $M$ candidate aggregation, and up to $T$ refinement rounds
- **Unified Evolution Support**: The framework supports both `self-evolve` (generator-only) and `co-evolve` (critic-guided) inference-time refinement
- **Variant-specific SDPO Fine-Tuning**: We provide SDPO-based fine-tuning recipes tailored to both self-evolve and co-evolve training targets
- **Experience Memory Bank**: Accumulated experience provides enough mutation sources for online mutation and adaptive routing in harder cases


## Installation

### Inference

```bash
# Clone repository
git clone https://github.com/valleysprings/TTS2.git
cd TTS2

# Create and activate conda environment
conda create -n tts2 python=3.10 -y
conda activate tts2

# Dependencies for inference / evaluation
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.6.3 ray flash-attn --no-build-isolation
pip install -r requirements.txt
pip install wandb IPython matplotlib sqlparse func_timeout nltk ijson

# Local source path
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

### Training

For training, add the stack that matches your pipeline:

```bash
# SFT
pip install llamafactory trl peft

# Standard GRPO / VERL training
pip install verl==0.6.0
```

`SDPO` is separate from the minimal training install above. The multi-turn SDPO pipeline under `sh/multi_turn/training/generator/pipeline/` expects an additional SDPO-enabled VERL checkout and uses `SDPO_VERL_ROOT` at runtime:

```bash
# Example: point to an SDPO-capable VERL workspace
export SDPO_VERL_ROOT=/path/to/SDPO
export PYTHONPATH="$SDPO_VERL_ROOT:$PWD/src:$PYTHONPATH"
```

The standalone two-stage SDPO launchers under `sh/multi_turn/training/generator/pipeline/` check that `$SDPO_VERL_ROOT/verl` exists and then start the online self-distillation path with `actor.policy_loss.loss_mode=sdpo`. The canonical build entrypoint is `sh/multi_turn/training/generator/pipeline/build_sdpo_seed_dataset.sh`, which prepares a model-agnostic SynSQL seed dataset; stage-1 execution conditioning is produced online during rollout, and the stage launchers can auto-build the seed parquet when missing. `pip install verl==0.6.0` is enough for standard VERL-based GRPO training, but not for the SDPO pipeline in this repo.

## Quick Start

### Test-Time Scaling

```bash
# Environment setup
export PYTHONPATH="$PWD/src:$PYTHONPATH"

# Self-Evolve
VERSION=self-evolve PROMPT_STYLE=no_exec bash sh/multi_turn/self-evolve/bird_full.sh

# Co-Evolve (Recommended)
VERSION=co-evolve bash sh/multi_turn/co-evolve/bird_full.sh

# Co-Evolve with experience mode
VERSION=adaptive bash sh/multi_turn/co-evolve/bird_full.sh

# With sample limit (for quick testing)
LIMIT=100 VERSION=co-evolve bash sh/multi_turn/co-evolve/bird_full.sh
```

## Project Structure

```
TTS2/
├── src/
│   ├── run.py                    # Main entry point
│   ├── base/                     # Base components
│   │   ├── structures.py             # Candidate/Problem dataclasses
│   │   ├── generator.py              # Generator operator (SQL generation)
│   │   ├── critic.py                 # Critic operator (scoring + target)
│   │   ├── code_exec.py              # SQL execution helpers
│   │   ├── llm_exec.py               # Batched LLM execution
│   │   ├── router.py                 # Adaptive routing helpers
│   │   └── early_stop.py             # Early stopping policy
│   ├── memory/                   # Candidate management
│   │   ├── pool.py                   # Candidate + experience pool
│   │   ├── score.py                  # Temporal decay + consistency bonus
│   │   └── selection.py              # Sampling strategies
│   ├── variants/                 # Method implementations
│   │   ├── self_evolve.py            # Generator-only refinement
│   │   ├── co_evolve.py              # Critic-guided refinement
│   │   └── README.md                 # Variant-specific notes
│   ├── prompt/                   # Prompt templates
│   ├── config/                   # LLM configuration
│   ├── trainer/                  # Training utilities
│   └── utils/                    # Utilities
│       ├── eval/                     # Evaluation (sql_execution, grid_eval)
│       ├── parser/                   # Parsing (llm, args)
│       ├── preprocess/               # Data loading
│       └── logger/                   # Logging utilities
├── sh/
│   ├── multi_turn/               # Multi-turn experiments
│   │   ├── self-evolve/             # Self-evolve launch scripts
│   │   ├── co-evolve/               # Co-evolve launch scripts
│   │   ├── co-evolve-gold/          # Gold-assisted teacher scripts
│   │   ├── standard/                # Standard evaluation entry points
│   │   └── training/                # Training scripts
│   └── single_turn/              # Single-turn experiments
├── data/
│   ├── Spider/                   # Spider dataset
│   └── BIRD/                     # BIRD dataset
└── models/                       # Model checkpoints (symlink)
```

## Canonical Methods

| Feature | Self-Evolve | Co-Evolve (Recommended) | Co-Evolve + Experience |
|---------|-------------|-------------------------|------------------------|
| Refinement signal | Prompt aggregation | Critic diagnosis + execution | Critic diagnosis + experience memory |
| Verifier | SQL Execution | Execution + LLM Scoring | Execution + LLM Scoring |
| Routing | Fixed | Consistency-aware | Adaptive difficulty-aware |
| Auxiliary memory | No | No | Yes |
| Typical flag | `--method self-evolve` | `--method co-evolve` | `--method co-evolve --use-experience` |

See `src/variants/README.md` for detailed analyses of the proposed methods.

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
- [SDPO](https://github.com/lasgroup/SDPO) for self-distillation policy optimization
- [vLLM](https://github.com/vllm-project/vllm) for efficient inference
- [LlamaFactory](https://github.com/hiyouga/LLaMA-Factory) for SFT training

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
