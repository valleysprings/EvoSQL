# SQL-R1: Training Natural Language to SQL Reasoning Model

<div align="center">
<p>
<a href="https://dataarctech.github.io/SQL-R1/"><img src="https://img.shields.io/badge/🏠_Homepage-blue?style=for-the-badge"/></a>
<a href="https://arxiv.org/abs/2504.08600"><img src="https://img.shields.io/badge/arXiv-red?style=for-the-badge&logo=arxiv"/></a>
<a href="https://github.com/MPX0222/SQL-R1"><img src="https://img.shields.io/badge/GitHub-black?style=for-the-badge&logo=github"/></a>
<a href="https://huggingface.co/MPX0222forHF/SQL-R1-7B"><img src="https://img.shields.io/badge/HuggingFace-FF9D00?style=for-the-badge&logo=huggingface"/></a>
</p>
</div>

**SQL-R1** is a Natural Language to SQL (NL2SQL) reasoning model trained using Reinforcement Learning algorithms. It achieves **88.6% execution accuracy** on Spider and **67.1%** on BIRD benchmarks.

## 🚀 Quick Links

- **[Full Documentation →](doc/README.md)** - Complete project documentation
- **[Documentation Index →](doc/INDEX.md)** - Organized guide to all documentation
- **[Quick Start Guide →](doc/QUICK_START_DAPO.md)** - Get started in 5 minutes
- **[Claude Code Guide →](doc/CLAUDE.md)** - For Claude Code users

## 📦 Installation

```bash
# Clone repository
git clone https://github.com/MPX0222/SQL-R1.git
cd SQL-R1

# Install dependencies
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.6.3 ray flash-attn --no-build-isolation
pip install -e .
pip install wandb IPython matplotlib sqlparse func_timeout nltk ijson
```

See [doc/README.md](doc/README.md) for detailed installation instructions.

## 🎯 Quick Start

```bash
# Training (DAPO recommended)
bash sh/training/qwen7b_dapo.sh

# Inference
bash sh/inference/qwen7b_inference.sh

# Evaluation
bash eval/script/qwen7b/eval_spider-qwen7B-grpo-step30.sh
```

## 📚 Documentation

All documentation is organized in the [`doc/`](doc/) directory:

### Essential Docs
- [README.md](doc/README.md) - Project overview and complete guide
- [INDEX.md](doc/INDEX.md) - Documentation index and navigation
- [CLAUDE.md](doc/CLAUDE.md) - Claude Code user guide
- [QUICK_START_DAPO.md](doc/QUICK_START_DAPO.md) - Fast track to training

### Advanced Topics
- [ALGORITHM_COMPARISON.md](doc/ALGORITHM_COMPARISON.md) - GRPO vs DRGRPO vs DAPO
- [DAPO_CONFIGURATION.md](doc/DAPO_CONFIGURATION.md) - DAPO setup guide
- [OPTIMIZATION_SUMMARY.md](doc/OPTIMIZATION_SUMMARY.md) - Performance optimizations
- [CHECKPOINT_MERGING.md](doc/CHECKPOINT_MERGING.md) - Model checkpoint management

## 📊 Project Structure

```
SQL-R1/
├── doc/                  # 📚 All documentation
├── sh/                   # 🔧 Training & inference scripts
│   ├── training/        # Training scripts by model
│   └── inference/       # Inference scripts by model
├── eval/                # 📊 Evaluation scripts and tools
│   └── script/          # Organized by model type
├── src/                 # 💻 Source code
├── rewards/             # 🎯 Reward function implementations
├── data/                # 📁 Datasets (Spider, BIRD)
└── verl/                # ⚙️ VERL framework
```

## 🤖 Model Weights

| Model | Size | HuggingFace | ModelScope |
|-------|------|-------------|------------|
| SQL-R1 (3B) | 3B | [🤗 Download](https://huggingface.co/MPX0222forHF/SQL-R1-3B) | - |
| SQL-R1 (7B) | 7B | [🤗 Download](https://huggingface.co/MPX0222forHF/SQL-R1-7B) | [🤖 Download](https://www.modelscope.cn/models/MPX0222/SQL-R1-7B) |
| SQL-R1 (14B) | 14B | [🤗 Download](https://huggingface.co/MPX0222forHF/SQL-R1-14B) | - |

## 🎓 Key Features

- **Multiple RL Algorithms**: GRPO, DRGRPO, DAPO
- **VLLM-based Inference**: Fast tensor parallel and data parallel modes
- **Custom Reward Functions**: SQL execution validation
- **Production Ready**: Comprehensive scripts and documentation

## 📖 Citation

```bibtex
@article{ma2025sql,
  title={SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning},
  author={Ma, Peixian and Zhuang, Xialie and Xu, Chengjin and Jiang, Xuhui and Chen, Ran and Guo, Jian},
  journal={arXiv preprint arXiv:2504.08600},
  year={2025}
}
```

## 📝 License

See [doc/LICENSE](doc/LICENSE) for license information.

## 🙏 Acknowledgments

We thank [OmniSQL](https://github.com/RUCKBReasoning/OmniSQL) for their evaluation code and database information retrieval code.

---

**For complete documentation, please visit the [`doc/`](doc/) directory or start with [doc/INDEX.md](doc/INDEX.md).**
