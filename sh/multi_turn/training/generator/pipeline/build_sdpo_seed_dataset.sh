#!/bin/bash
set -euo pipefail

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

DATASET=${DATASET:-synsql}
SYNSQL_DIR=${SYNSQL_DIR:-data/SynSQL-2.5M}
SYNSQL_SPLIT=${SYNSQL_SPLIT:-full}
SAMPLE_SIZE=${SAMPLE_SIZE:-5000}
VAL_RATIO=${VAL_RATIO:-0.05}
SEED=${SEED:-42}
OUTPUT_DIR=${OUTPUT_DIR:-data/training/sdpo/$DATASET}

python -m utils.training.sdpo_seed_dataset \
  --synsql-dir "$SYNSQL_DIR" \
  --synsql-split "$SYNSQL_SPLIT" \
  --output-dir "$OUTPUT_DIR" \
  --sample-size "$SAMPLE_SIZE" \
  --val-ratio "$VAL_RATIO" \
  --seed "$SEED" \
  "$@"
