# Multi-turn SDPO Training Pipelines

This directory contains the canonical online training entrypoints for multi-turn SDPO.

## Canonical Path

The canonical SDPO path is the standalone two-stage VERL pipeline:

- `qwen/stage1.sh`
- `qwen/stage2.sh`
- `qwen/two_stage.sh`
- `common_config.sh`
- `src/config/training.yaml`
- `standard/stage1/*.sh`
- `standard/stage2/*.sh`

This path is KL/distillation-only.
It does not rely on handcrafted external reward shaping, `next_target`, `issues`, or `root_causes`.

## Two-stage SDPO Design

Stage 1 is implicit world modeling.

- student rollout prompt:
  `prompt_stage1`
- student rollout format:
  the model must first elicit a predicted execution outcome in `<execution>...</execution>`, then emit SQL
- teacher condition:
  rollout-conditioned execution result from `reward_extra_info.world_model_exec_block`
- objective:
  align `pi(y | x)` with `pi(y | x, exec(y))`, where `exec(y)` is privileged teacher-side feedback computed from the rollout SQL

Stage 2 is privileged GT distillation.

- student rollout prompt:
  `prompt_stage2`
- student initialization:
  stage-2 training starts from the latest stage-1 actor checkpoint for the same model by default
- teacher conditions:
  `extra_info.stage2_teacher_gt_block`
  `extra_info.stage2_teacher_gt_exec_block`
- objective:
  align `pi(y | x)` with `pi(y | x, gt, gt_exec)`, where both ground-truth SQL and its execution result are privileged teacher-only context

Both stages use VERL SDPO with:

- `policy_loss.loss_mode=sdpo`
- rollout log-prob collection enabled
- top-k KL distillation with optional tail bucket
- token-level IS correction
- stage-1 online exec teacher at `src/trainer/rewards/sdpo_exec_teacher.py`
- stage-2 no-op scorer at `src/trainer/rewards/sdpo_noop.py`
- auto-adjusted `actor_rollout_ref.rollout.agent.num_workers` so on-policy rollout batches are divisible across agent-loop workers

## Recommended Workflow

1. All training defaults now live in `src/config/training.yaml`.
2. Run stage 1 with the default selector (`qwen2.5-coder-7b`):
   `bash sh/training/sdpo/qwen/stage1.sh`
3. Run a specific selector:
   `MODEL_SELECTOR=qwen3-4b-nothink DATASET=bird bash sh/training/sdpo/qwen/stage1.sh`
4. Run multiple selectors:
   `MODELS=qwen3-4b-think,qwen3-8b-nothink DATASET=bird bash sh/training/sdpo/qwen/stage1.sh`
5. Run all supported selectors:
   `MODELS=all DATASET=bird bash sh/training/sdpo/qwen/stage1.sh`
6. Run stage 2:
   `MODEL_SELECTOR=qwen3-4b-think DATASET=bird bash sh/training/sdpo/qwen/stage2.sh`
   if `MODEL_PATH` is unset, the script picks the latest stage-1 actor checkpoint automatically
7. Run both stages sequentially:
   `MODEL_SELECTOR=qwen3-8b-nothink DATASET=bird bash sh/training/sdpo/qwen/two_stage.sh`
8. Seed parquet is built inline when missing.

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
