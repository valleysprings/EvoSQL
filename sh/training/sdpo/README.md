# SDPO Deduction/Induction Training Pipelines

This directory contains the canonical VERL training entrypoints for SDPO deduction and induction.

## Canonical Path

The canonical SDPO path is:

- `common_config.sh`
- `standard/deduction.sh`
- `standard/induction.sh`
- model wrappers under `qwen/`

This path is KL/distillation-only.
It does not rely on handcrafted external reward shaping, `next_target`, `issues`, or `root_causes`.

## Two-prompt SDPO Design

Deduction elicits execution output from a SQL query.

- student rollout prompt:
  `prompt_deduction`
- student rollout format:
  `<execution>...</execution>`
- privileged teacher condition:
  execution output `e^d`

Induction elicits SQL from execution feedback.

- student rollout prompt:
  `prompt_induction`
- student initialization:
  induction starts from the latest deduction actor checkpoint for the same model by default
- privileged teacher condition:
  SQL query `q`

Both stages use VERL SDPO with:

- `policy_loss.loss_mode=sdpo`
- rollout log-prob collection enabled
- top-k KL distillation with optional tail bucket
- token-level IS correction
- static privileged teacher at `src/trainer/rewards/sdpo_gt_exec.py`
- auto-adjusted `actor_rollout_ref.rollout.agent.num_workers` so on-policy rollout batches are divisible across agent-loop workers

## Recommended Workflow

1. All training defaults live in `src/config/sdpo.yaml`.
2. Run deduction:
   `MODEL_SELECTOR=qwen3-4b-nothink DATASET=bird bash sh/training/sdpo/standard/deduction.sh`
3. Run induction:
   `MODEL_SELECTOR=qwen3-4b-nothink DATASET=bird bash sh/training/sdpo/standard/induction.sh`
4. Seed parquet is built inline when missing or stale.

## Dataset Selection

- supported datasets:
  `bird`, `synsql`, `spider`
- default dataset:
  `bird`
- supported model selectors:
  `qwen2.5-coder-7b`
  `qwen3-4b-think`
  `qwen3-4b-nothink`
  `qwen3-8b-think`
  `qwen3-8b-nothink`
- thinking is controlled by the selector, not by ad-hoc shell defaults

## Data Layout

- dataset:
  `data/training/sdpo/<dataset>/`
  canonical training files are `train.parquet` and `val.parquet`
- stage 1 checkpoints:
  `checkpoints/training/sdpo/stage1_exec/<dataset>/<model>/`
- stage 2 checkpoints:
  `checkpoints/training/sdpo/stage2_gt/<dataset>/<model>/`

## Scope

This directory keeps only the standalone two-stage SDPO path.
Old GRPO launchers, old turn-level SDPO launchers, standalone outer `sdpo_*.sh` wrappers, the `other/` batch wrappers, and old reward-shaped generator training entrypoints are removed on purpose.
