# Multi-turn Generator Training Pipelines

This directory contains the canonical online training entrypoints for generator SDPO.

## Canonical Path

The canonical SDPO path is now the standalone two-stage VERL pipeline:

- `build_sdpo_seed_dataset.sh`
- `sdpo_exec_stage.sh`
- `sdpo_gt_stage.sh`
- `sdpo_two_stage.sh`
- `standard/stage1/*.sh`
- `standard/stage2/*.sh`
- `qwen/stage1.sh`
- `qwen/stage2.sh`
- `qwen/two_stage.sh`
- `other/stage1.sh`
- `other/stage2.sh`
- `other/two_stage.sh`
- `sdpo_two_stage_all.sh`

This path is KL/distillation-only.
It does not rely on handcrafted external reward shaping, `next_target`, `issues`, or `root_causes`.

## Two-stage SDPO Design

Stage 1 is implicit world modeling.

- student rollout prompt:
  `prompt_stage1`
- teacher condition:
  rollout-conditioned execution result from `reward_extra_info.world_model_exec_block`
- objective:
  align `pi(y | x)` with `pi(y | x, exec(y))`

Stage 2 is privileged GT distillation.

- student rollout prompt:
  `prompt_stage2`
- teacher conditions:
  `extra_info.stage2_teacher_gt_block`
  `extra_info.stage2_teacher_gt_exec_block`
- objective:
  align `pi(y | x)` with `pi(y | x, gt, gt_exec)`

Both stages use VERL SDPO with:

- `policy_loss.loss_mode=sdpo`
- rollout log-prob collection enabled
- top-k KL distillation with optional tail bucket
- token-level IS correction
- stage-1 online exec teacher at `src/trainer/rewards/sdpo_exec_teacher.py`
- stage-2 no-op scorer at `src/trainer/rewards/sdpo_noop.py`
- auto-adjusted `actor_rollout_ref.rollout.agent.num_workers` so on-policy rollout batches are divisible across agent-loop workers

## Recommended Workflow

1. Build the seed dataset explicitly if you want:
   `bash sh/multi_turn/training/generator/pipeline/build_sdpo_seed_dataset.sh`
2. Or just run stage 1 directly:
   `bash sh/multi_turn/training/generator/pipeline/sdpo_exec_stage.sh`
   missing seed parquet will be built automatically
3. Run stage 2 only:
   `MODEL_PATH=/path/to/stage1/global_step_x/actor/huggingface bash sh/multi_turn/training/generator/pipeline/sdpo_gt_stage.sh`
4. Or run both sequentially:
   `bash sh/multi_turn/training/generator/pipeline/sdpo_two_stage.sh`
5. Run the first 4 models:
   `bash sh/multi_turn/training/generator/pipeline/qwen/stage1.sh`
   `bash sh/multi_turn/training/generator/pipeline/qwen/stage2.sh`
   `bash sh/multi_turn/training/generator/pipeline/qwen/two_stage.sh`
6. Run one specific model:
   `bash sh/multi_turn/training/generator/pipeline/standard/stage1/sql-r1-3b.sh`
   `bash sh/multi_turn/training/generator/pipeline/standard/stage2/sql-r1-3b.sh`
7. Run the other 4 models:
   `bash sh/multi_turn/training/generator/pipeline/other/stage1.sh`
   `bash sh/multi_turn/training/generator/pipeline/other/stage2.sh`
   `bash sh/multi_turn/training/generator/pipeline/other/two_stage.sh`
8. Run all 8 models:
   `bash sh/multi_turn/training/generator/pipeline/sdpo_two_stage_all.sh`

## Data Layout

- dataset:
  `data/multi_turn/generator/sdpo/seed/<dataset>/`
  canonical training files are `train.parquet` and `val.parquet`
- stage 1 checkpoints:
  `checkpoints/multi_turn/generator/sdpo/two_stage/stage1_exec/<dataset>/<model>/`
- stage 2 checkpoints:
  `checkpoints/multi_turn/generator/sdpo/two_stage/stage2_gt/<dataset>/<model>/`

## Scope

This directory keeps only the standalone two-stage SDPO path.
Old GRPO launchers, old turn-level SDPO launchers, and old reward-shaped generator training entrypoints are removed on purpose.
