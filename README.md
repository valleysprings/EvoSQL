# EvoSQL: Memory-Augmented Critic-Generator Co-Evolution for Text-to-SQL

<div align="center">
  <a href="#"><img src="https://img.shields.io/badge/arXiv-Paper-red?style=for-the-badge&logo=arxiv" alt="Paper"/></a>
  <a href="https://github.com/valleysprings/tts2"><img src="https://img.shields.io/badge/GitHub-Code-black?style=for-the-badge&logo=github" alt="Code"/></a>
</div>

EvoSQL is a test-time scaling framework for Text-to-SQL. It wraps a base SQL generator with execution, LLM-based critique, problem-local candidate memory, utility-guided aggregation, and early stopping. The repository also keeps the single-turn and self-evolve baselines, plus SDPO training recipes for execution-aware post-training.

The main idea is to turn SQL generation into a short multi-round search process. A generator proposes candidate SQL programs, an executor records deterministic database feedback, a critic diagnoses and scores candidates, and a memory pool feeds useful candidates and diagnoses back into later rounds.

## Overview

<div align="center">
  <img src="images/co-evolve-paradigm.png" alt="Text-to-SQL scaling paradigms" width="420"/>
  <p><em>EvoSQL compares self-consistency, self-refine, self-evolve, and critic-guided co-evolve for Text-to-SQL.</em></p>
</div>

<div align="center">
  <img src="images/co-evolve-pipeline.png" alt="EvoSQL pipeline" width="820"/>
  <p><em>Co-Evolve pipeline: generation, two-stage verification with execution and LLM critique, utility-guided memory update, payload sampling, aggregation, and final SQL selection.</em></p>
</div>

<div align="center">
  <img src="images/self-evolve-pipeline.png" alt="Self-Evolve pipeline" width="820"/>
  <p><em>Self-Evolve pipeline (ablation): generator-only aggregation over previous SQL candidates and execution feedback, without the LLM critic or utility-based selection used in Co-Evolve.</em></p>
</div>

EvoSQL contains four practical components:

- `single`: single-turn generation and Maj@K style baselines.
- `self-evolve`: generator-only multi-round aggregation over previous candidates.
- `co-evolve`: critic-guided multi-round evolution with execution feedback and candidate memory.
- `SDPO`: two-stage execution-aware post-training for deduction and induction.

## Paper Results

The paper evaluates EvoSQL on Spider and BIRD with strict execution accuracy. With the same Maj@16 candidate budget, EvoSQL improves all tested open-source backbones in the base setting, with the largest gain on BIRD-Dev for Qwen2.5-Coder-3B.

| Backbone | Spider-Dev | Spider-Test | BIRD-Dev |
| --- | ---: | ---: | ---: |
| Coder-3B | 76.40 -> 77.85 (+1.45) | 76.01 -> 76.99 (+0.98) | 51.24 -> 60.43 (+9.19) |
| Coder-7B | 80.08 -> 81.53 (+1.45) | 81.23 -> 81.32 (+0.09) | 61.60 -> 63.04 (+1.44) |
| Qwen3-4B | 84.53 -> 84.82 (+0.29) | 82.35 -> 82.95 (+0.60) | 65.19 -> 66.56 (+1.37) |
| SQL-R1 | 83.08 -> 83.46 (+0.38) | 83.74 -> 84.63 (+0.89) | 65.65 -> 67.14 (+1.49) |

The default co-evolution recipe in this repository follows the paper setting: `K=16`, `T=3`, `M=1`, `gamma=0.9`, `consistency_weight=0.3`, and `tau=8.0`.

## Repository Layout

```text
.
├── src/
│   ├── run.py                         # Unified inference/evaluation entry point
│   ├── base/                          # Generator, critic, execution, routing, early stop
│   ├── memory/                        # Candidate pool, scoring, payload selection
│   ├── prompt/                        # Generator, critic, router, SDPO prompts
│   ├── variants/
│   │   ├── self_evolve.py             # Generator-only evolution
│   │   └── co_evolve.py               # Critic-guided co-evolution
│   ├── trainer/                       # Reward managers and SQL rewards
│   └── utils/
│       ├── eval/                      # Spider/BIRD evaluation and result summaries
│       ├── parser/                    # CLI and LLM-output parsing
│       ├── preprocess/                # Dataset/schema loaders
│       └── training/                  # SDPO data and checkpoint utilities
├── sh/
│   ├── single_turn/                   # Single-turn and Maj@K launchers
│   ├── multi_turn/                    # Self-evolve/co-evolve launchers
│   └── training/
│       ├── grpo/                      # GRPO launchers (legacy, used for initialization of some non-reasoning model)
│       └── sdpo/                      # Canonical two-stage SDPO launchers
├── data/
│   ├── BIRD/
│   ├── Spider/
│   ├── SynSQL-2.5M/
│   └── training/
├── models/                            # Local model directories or symlinks
├── checkpoints/                       # Training checkpoints
├── eval_tmp/                          # Inference outputs
└── logs/                              # Shell, execution, and LLM debug logs
```

## Installation

The code is developed for Python 3.10, PyTorch, vLLM, and local Hugging Face style model directories.

```bash
conda create -n EvoSQL python=3.10 -y
conda activate EvoSQL

pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.6.3 ray flash-attn --no-build-isolation
pip install -r requirements.txt
pip install wandb IPython matplotlib sqlparse func_timeout nltk ijson

export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

For offline local runs, the launch scripts set:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER=0
export VLLM_USE_FLASHINFER_SAMPLER=0
```

## Data and Models

Expected data locations are already reflected in the repository loaders:

- BIRD: `data/BIRD/`
- Spider: `data/Spider/`
- SynSQL: `data/SynSQL-2.5M/`
- SDPO training parquet files: `data/training/<dataset>/train.parquet` and `val.parquet`

Expected model locations are defined in `sh/single_turn/common_config.sh` and `sh/multi_turn/common_config.sh`, for example:

- `models/qwen2.5-coder-3b`
- `models/qwen2.5-coder-7b`
- `models/qwen3-4b`
- `models/sql-r1-7b`
- `models/omnisql-7b`

## Quick Start

Run a small co-evolve job directly through the unified Python entry point:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"

python src/run.py \
  --method co-evolve \
  --model models/qwen3-4b \
  --model-tag qwen3-4b \
  --dataset bird \
  --split dev \
  --output eval_tmp/limit20/co-evolve/qwen3-4b/origin/bird \
  --limit 20 \
  --K 16 \
  --M-list 1 \
  --T 3 \
  --tp-size 1 \
  --dtype bfloat16 \
  --debug
```

Run the generator-only self-evolve counterpart:

```bash
python src/run.py \
  --method self-evolve \
  --prompt-style no_exec \
  --model models/qwen3-4b \
  --model-tag qwen3-4b \
  --dataset bird \
  --output eval_tmp/limit20/self-evolve/qwen3-4b/origin/bird \
  --limit 20 \
  --K 16 \
  --M-list 1 \
  --T 3 \
  --tp-size 1
```

Run a single-turn baseline:

```bash
python src/run.py \
  --method single \
  --model models/qwen3-4b \
  --model-tag qwen3-4b \
  --dataset bird \
  --output eval_tmp/limit20/single/qwen3-4b/base/bird \
  --limit 20 \
  --K 16 \
  --tp-size 1
```

## Launch Scripts

The shell wrappers are the preferred way to run larger experiments because they set output paths, logging paths, offline flags, and method-specific arguments consistently.

```bash
# Co-evolve on BIRD with the default public recipe
VERSION=co-evolve LIMIT=200 K=16 EXP_T=3 EXP_M_LIST=1 \
  bash sh/multi_turn/co-evolve/base/bird_qwen.sh

# Self-evolve on BIRD
VERSION=self-evolve PROMPT_STYLE=no_exec LIMIT=200 K=16 EXP_T=3 EXP_M_LIST=1 \
  bash sh/multi_turn/self-evolve/base/bird_qwen.sh

# Spider-Dev co-evolve
VERSION=co-evolve LIMIT=200 K=16 EXP_T=3 EXP_M_LIST=1 \
  bash sh/multi_turn/co-evolve/base/spider_qwen.sh

# Single-turn baseline
LIMIT=200 K=16 SINGLE_TURN_MODE=single \
  bash sh/single_turn/base/bird_qwen35_nothink.sh
```

For local debugging on the current machine, set:

```bash
export TTS2_AUTO_RLAUNCH=0
export LOCAL_DEBUG=1
```

## Co-Evolve Configuration

Most inference defaults live in `src/config/evolve_config.yaml`. Common runtime overrides are exposed by `sh/multi_turn/common_config.sh`.

| Variable / Arg | Meaning | Default |
| --- | --- | --- |
| `VERSION` | `self-evolve` or `co-evolve` | `co-evolve` |
| `K`, `--K` | candidates sampled per round | `16` |
| `EXP_T`, `--T` | max evolution rounds | `3` |
| `EXP_M_LIST`, `--M-list` | retrieved payload size(s) | `1` |
| `CRITIC_MODE` | critic strategy | `no-group` |
| `CRITIC_PROMPT` | critic scoring prompt | `1_score` |
| `TTS2_CRITIC_MODEL`, `--critic-model` | separate critic model path | config default |
| `--gamma` | time discount for older candidates | `0.9` |
| `--consistency-weight` | execution-consistency bonus weight | `0.3` |
| `--tau` | confidence threshold for consistency | `8.0` |

Supported critic modes in the current shell wrapper are:

- `no-group`: score each candidate independently.
- `group`: score all candidates in one prompt.
- `group-cluster-no-score`: rank or eliminate execution clusters without per-round numeric scores.
- `group-cluster-score`: score cluster representatives and propagate scores.
- `pairwise-reward`: rerank cluster representatives with a reward model.

## SDPO Training

The canonical SDPO implementation is under `sh/training/sdpo/`. It is a two-stage VERL path:

1. Deduction: predict execution feedback from SQL.
2. Induction: predict SQL from execution-aware feedback.

Defaults are in `src/config/sdpo.yaml`; model wrappers are under `sh/training/sdpo/qwen/`.

```bash
# Stage 1: deduction
MODEL_SELECTOR=qwen3-4b-nothink DATASET=bird \
  bash sh/training/sdpo/standard/deduction.sh

# Stage 2: induction, initialized from the stage-1 actor by default
MODEL_SELECTOR=qwen3-4b-nothink DATASET=bird \
  bash sh/training/sdpo/standard/induction.sh
```

Training outputs are written under:

```text
checkpoints/training/sdpo/stage1_deduction/<dataset>/<model>/
checkpoints/training/sdpo/stage2_induction/<dataset>/<model>/
```

GRPO launchers are also kept under `sh/training/grpo/` for standard RLVR-style training experiments.

## Outputs and Evaluation

Inference outputs are written to `eval_tmp/`, while detailed logs go to `logs/`. The unified runner produces result JSON/CSV files and grid-search summaries such as:

```text
eval_tmp/.../grid_search_results_strict.csv
eval_tmp/.../grid_search_results_permute.csv
eval_tmp/.../*_results.json
logs/multi_turn/.../shell.log
logs/.../llm/
logs/.../execution/
```

Use `EVAL_ONLY=1` to skip model generation and recompute evaluation from existing outputs. Use `BEST_OF_K_RERANK=1` with eval-only runs when you want the Best-of-K reranker path.

## Citation

```bibtex
@misc{zhou2026EvoSQL,
  title        = {EvoSQL: Memory-Augmented Critic-Generator Co-Evolution for Text-to-SQL},
  author       = {Jiawei Zhou and Jianwei Wang and Chenyu Zhou and Chaojian Shi and Ming Dong and Kai Wang},
  year         = {2026},
  howpublished = {\url{https://github.com/valleysprings/tts2}}
}
```

## Acknowledgments

- [OmniSQL](https://github.com/RUCKBReasoning/OmniSQL) for SQL evaluation
- [SQL-R1](https://github.com/DataArcTech/SQL-R1) for using SQL-R1-7B model
- [RSA](https://github.com/HyperPotatoNeo/RSA) for initial inspiration of Self-Evolve
- [VeRL](https://github.com/volcengine/verl) for RL training framework
- [SDPO](https://github.com/lasgroup/SDPO) for self-distillation policy optimization
- [vLLM](https://github.com/vllm-project/vllm) for efficient inference

## License

This project is released under the MIT License. See `LICENSE` for details.
