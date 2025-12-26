#!/bin/bash
# Bird DRGRPO: Lineage-based evolution on GPU 4-7
# Usage: LIMIT=200 bash run_lineage.sh

set -e

VERSION=lineage
DELAY=${DELAY:-0}
LIMIT=${LIMIT:-200}
RESUME=${RESUME:-0}
export VERSION LIMIT RESUME
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}/../../.."
BIRD_DIR="${BASE_DIR}/standard/bird"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${VERSION}/bird/drgrpo"

mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Bird DRGRPO: Lineage on GPU 4-7"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME}"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpu=$1; local script=$2; local log=$3
    CUDA_VISIBLE_DEVICES=$gpu VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME bash "$script" > "$log" 2>&1 &
    echo "  GPU $gpu: $(basename $script) (PID: $!)"
}

echo "Starting Bird drgrpo lineage experiments..."
run_on_gpu 4 "${BIRD_DIR}/drgrpo/qwen3b.sh" "${LOG_DIR}/qwen3b.log"
run_on_gpu 5 "${BIRD_DIR}/drgrpo/qwen3-4b.sh" "${LOG_DIR}/qwen3-4b.log"
run_on_gpu 6 "${BIRD_DIR}/drgrpo/qwen7b.sh" "${LOG_DIR}/qwen7b.log"
run_on_gpu 7 "${BIRD_DIR}/drgrpo/qwen3-30b.sh" "${LOG_DIR}/qwen3-30b.log"

echo ""
echo "Monitor: tail -f ${LOG_DIR}/*.log"
echo "Waiting for all experiments to complete..."
wait
echo "Bird DRGRPO lineage completed!"
