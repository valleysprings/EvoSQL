#!/bin/bash
# BIRD DRGRPO: 6 versions in 3 batches (8 GPU)
# Usage: LIMIT=200 bash run_all.sh

set -e
LIMIT=${LIMIT:-10}
export LIMIT
[ "$LIMIT" -gt 0 ] 2>/dev/null && LIMIT_PREFIX="limit${LIMIT}/" || LIMIT_PREFIX="full/"
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}composition/bird/drgrpo"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_all_$(date '+%Y%m%d_%H%M%S').log"

trap '' HUP

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

log "========================================================================"
log "BIRD DRGRPO: 6 versions in 3 batches (8 GPU)"
log "LIMIT: ${LIMIT}"
log "Batch 1: v1 (0-3) + v2 (4-7)"
log "Batch 2: v3 (0-3) + v3-overgen (4-7)"
log "Batch 3: v3-force (0-3) + v3-force-overgen (4-7)"
log "========================================================================"

# Batch 1
log "========== Batch 1: v1 + v2 =========="
START1=$(date +%s)
VERSION=v1 bash "${SCRIPT_DIR}/run_0-3.sh" &
PID1=$!
VERSION=v2 bash "${SCRIPT_DIR}/run_4-7.sh" &
PID2=$!
log "Running: v1 (PID=$PID1), v2 (PID=$PID2)"
wait $PID1 $PID2
END1=$(date +%s)
log "Batch 1 completed in $((END1-START1))s"

# Batch 2
log "========== Batch 2: v3 + v3-overgen =========="
START2=$(date +%s)
VERSION=v3 bash "${SCRIPT_DIR}/run_0-3.sh" &
PID1=$!
VERSION=v3-overgen bash "${SCRIPT_DIR}/run_4-7.sh" &
PID2=$!
log "Running: v3 (PID=$PID1), v3-overgen (PID=$PID2)"
wait $PID1 $PID2
END2=$(date +%s)
log "Batch 2 completed in $((END2-START2))s"

# Batch 3
log "========== Batch 3: v3-force + v3-force-overgen =========="
START3=$(date +%s)
VERSION=v3-force bash "${SCRIPT_DIR}/run_0-3.sh" &
PID1=$!
VERSION=v3-force-overgen bash "${SCRIPT_DIR}/run_4-7.sh" &
PID2=$!
log "Running: v3-force (PID=$PID1), v3-force-overgen (PID=$PID2)"
wait $PID1 $PID2
END3=$(date +%s)
log "Batch 3 completed in $((END3-START3))s"

TOTAL=$((END3-START1))
log "========================================================================"
log "BIRD DRGRPO All completed! Total: ${TOTAL}s"
log "Log: $LOG_FILE"
log "========================================================================"
