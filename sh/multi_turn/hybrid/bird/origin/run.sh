#!/bin/bash
# Hybrid: 同时运行 4 个 hybrid 实验
# 每个实验用 2 张卡 (generator + critic 各一张)
set -e

LIMIT=${LIMIT:-200}
export LIMIT
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}hybrid/bird/origin"
mkdir -p "$LOG_DIR"

echo "========================================================================"
echo "Hybrid: 4 experiments on GPU 0-7 (4 GPUs each)"
echo "Limit: ${LIMIT}"
echo "========================================================================"

trap '' HUP

# Lineage
CUDA_VISIBLE_DEVICES=0,1,2,3 VERSION=lineage bash "${SCRIPT_DIR}/4b-gen-30b-critic.sh" > "${LOG_DIR}/lineage_4b-30b.log" 2>&1 &
echo "GPU 0,1,2,3: lineage 4b-gen-30b-critic (PID: $!)"

CUDA_VISIBLE_DEVICES=4,5,6,7 VERSION=lineage bash "${SCRIPT_DIR}/30b-gen-4b-critic.sh" > "${LOG_DIR}/lineage_30b-4b.log" 2>&1 &
echo "GPU 4,5,6,7: lineage 30b-gen-4b-critic (PID: $!)"

echo ""
echo "Monitor: tail -f ${LOG_DIR}/*.log"
wait
echo "Done!"
