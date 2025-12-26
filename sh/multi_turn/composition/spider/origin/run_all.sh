#!/bin/bash
# Spider Origin: Run both iteration and lineage
# Usage: LIMIT=200 bash run_all.sh

set -e
LIMIT=${LIMIT:-200}
RESUME=${RESUME:-0}
export LIMIT RESUME

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ "$LIMIT" -gt 0 ] 2>/dev/null && LIMIT_PREFIX="limit${LIMIT}/" || LIMIT_PREFIX="full/"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}composition/spider/origin"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_all_$(date '+%Y%m%d_%H%M%S').log"

trap '' HUP
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

log "========================================================================"
log "SPIDER ORIGIN: iteration + lineage"
log "LIMIT: ${LIMIT}"
log "========================================================================"

TOTAL_START=$(date +%s)

log "========== Starting: iteration =========="
START=$(date +%s)
bash "${SCRIPT_DIR}/run_iteration.sh"
END=$(date +%s)
log "iteration completed in $((END-START))s"

log "========== Starting: lineage =========="
START=$(date +%s)
bash "${SCRIPT_DIR}/run_lineage.sh"
END=$(date +%s)
log "lineage completed in $((END-START))s"

TOTAL_END=$(date +%s)
log "========================================================================"
log "SPIDER ORIGIN All completed! Total: $((TOTAL_END-TOTAL_START))s"
log "========================================================================"
