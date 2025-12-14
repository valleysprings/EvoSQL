#!/bin/bash
# SQL Complexity Analysis for checkpoint
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/../../.."

# Configuration
CHECKPOINT="${1:-}"
LIMIT="${LIMIT:-100}"

if [ -z "$CHECKPOINT" ]; then
    echo "Usage: $0 <checkpoint_path> [LIMIT=100]"
    echo ""
    echo "Example:"
    echo "  $0 eval_tmp/inference/full/v3/qwen3-4b/origin/bird/M1/checkpoints/iter_0.pkl"
    echo "  LIMIT=50 $0 eval_tmp/inference/full/v3/qwen3-4b/origin/bird/M1/checkpoints/iter_0.pkl"
    exit 1
fi

cd "$PROJECT_ROOT"

echo "========================================================================"
echo "SQL Complexity Analysis"
echo "========================================================================"
echo "Checkpoint: $CHECKPOINT"
echo "Limit: $LIMIT problems"
echo "========================================================================"

PYTHONPATH="$PWD/src/self-evolve:$PWD/src:$PYTHONPATH" python -m debug.analysis complexity \
    --checkpoint "$CHECKPOINT" \
    --limit "$LIMIT"
