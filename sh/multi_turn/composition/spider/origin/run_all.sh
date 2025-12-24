#!/bin/bash
# SPIDER ORIGIN: 6 versions sequential (8 GPU each)
# Usage: LIMIT=200 bash run_all.sh

set -e
LIMIT=${LIMIT:-200}
RESUME=${RESUME:-0}
export LIMIT
[ "$LIMIT" -gt 0 ] 2>/dev/null && LIMIT_PREFIX="limit${LIMIT}/" || LIMIT_PREFIX="full/"
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}composition/spider/origin"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_all_$(date '+%Y%m%d_%H%M%S').log"

trap '' HUP
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

log "========================================================================"
log "SPIDER ORIGIN: 6 versions sequential (8 GPU each)"
log "LIMIT: ${LIMIT}"
log "Versions: v1, v2, v3, v3-overgen, v3-force, v3-force-overgen"
log "========================================================================"

TOTAL_START=$(date +%s)
# for ver in v1 v2 v3 v3-overgen v3-force v3-force-overgen; do
for ver in v2 v3 v3-overgen v3-force; do
  log "========== Starting: $ver =========="
  START=$(date +%s)
  VERSION=$ver bash "${SCRIPT_DIR}/run.sh"
  END=$(date +%s)
  log "$ver completed in $((END-START))s"
done
TOTAL_END=$(date +%s)

log "========================================================================"
log "SPIDER ORIGIN All completed! Total: $((TOTAL_END-TOTAL_START))s"
log "Log: $LOG_FILE"
log "========================================================================"
