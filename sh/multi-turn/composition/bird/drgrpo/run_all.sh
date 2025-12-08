#!/bin/bash
# Bird DRGRPO All: 顺序运行所有 6 个版本 (GPU 4-7)
# Usage: LIMIT=200 bash run_all.sh

set -e

LIMIT=${LIMIT:-200}
export LIMIT
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then LIMIT_PREFIX="limit${LIMIT}/"; else LIMIT_PREFIX="full/"; fi
export LIMIT_PREFIX

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
trap '' HUP

echo "========================================================================"
echo "Bird DRGRPO All: 运行所有 6 个版本 (GPU 4-7)"
echo "========================================================================"
echo "LIMIT: ${LIMIT}"
echo "1. v1  2. v2  3. v3  4. v3-force  5. v3-overgen  6. v3-force-overgen"
echo "========================================================================"

# 1. v1
echo "[$(date '+%H:%M:%S')] Starting: v1"
bash "${SCRIPT_DIR}/run_4-7.sh" v1
echo "[$(date '+%H:%M:%S')] Completed: v1"

# 2. v2
echo "[$(date '+%H:%M:%S')] Starting: v2"
bash "${SCRIPT_DIR}/run_4-7.sh" v2
echo "[$(date '+%H:%M:%S')] Completed: v2"

# 3. v3
echo "[$(date '+%H:%M:%S')] Starting: v3"
bash "${SCRIPT_DIR}/run_4-7.sh" v3
echo "[$(date '+%H:%M:%S')] Completed: v3"

# 4. v3-force
echo "[$(date '+%H:%M:%S')] Starting: v3-force"
bash "${SCRIPT_DIR}/run_force.sh"
echo "[$(date '+%H:%M:%S')] Completed: v3-force"

# 5. v3-overgen
echo "[$(date '+%H:%M:%S')] Starting: v3-overgen"
bash "${SCRIPT_DIR}/run_overgen.sh"
echo "[$(date '+%H:%M:%S')] Completed: v3-overgen"

# 6. v3-force-overgen
echo "[$(date '+%H:%M:%S')] Starting: v3-force-overgen"
bash "${SCRIPT_DIR}/run_force_overgen.sh"
echo "[$(date '+%H:%M:%S')] Completed: v3-force-overgen"

echo "========================================================================"
echo "[$(date '+%H:%M:%S')] Bird DRGRPO All completed!"
echo "========================================================================"
