#!/bin/bash
# Bird All: 顺序运行所有 6 个 origin 配置 (GPU 0-3)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="logs/test_time_scaling/bird_all.log"

# 创建日志目录
mkdir -p "$(dirname "$LOG_FILE")"

# 忽略 SIGHUP，SSH断开后继续运行
trap '' HUP

echo "========================================================================"
echo "Bird All: 运行所有 6 个 Origin 配置 (GPU 0-3)"
echo "========================================================================"
echo "1. v1"
echo "2. v2"
echo "3. v3"
echo "4. v3-force"
echo "5. v3-overgen"
echo "6. v3-force-overgen"
echo "========================================================================"
echo ""

# 1. v1
echo "[$(date '+%H:%M:%S')] Starting: v1"
bash "${SCRIPT_DIR}/run_bird_origin 0-3.sh" v1
echo "[$(date '+%H:%M:%S')] Completed: v1"
echo ""

# 2. v2
echo "[$(date '+%H:%M:%S')] Starting: v2"
bash "${SCRIPT_DIR}/run_bird_origin 0-3.sh" v2
echo "[$(date '+%H:%M:%S')] Completed: v2"
echo ""

# 3. v3
echo "[$(date '+%H:%M:%S')] Starting: v3"
bash "${SCRIPT_DIR}/run_bird_origin 0-3.sh" v3
echo "[$(date '+%H:%M:%S')] Completed: v3"
echo ""

# 4. v3-force
echo "[$(date '+%H:%M:%S')] Starting: v3-force"
bash "${SCRIPT_DIR}/run_bird_origin_force.sh"
echo "[$(date '+%H:%M:%S')] Completed: v3-force"
echo ""

# 5. v3-overgen
echo "[$(date '+%H:%M:%S')] Starting: v3-overgen"
bash "${SCRIPT_DIR}/run_bird_origin_overgen 0-3.sh"
echo "[$(date '+%H:%M:%S')] Completed: v3-overgen"
echo ""

# 6. v3-force-overgen
echo "[$(date '+%H:%M:%S')] Starting: v3-force-overgen"
bash "${SCRIPT_DIR}/run_bird_origin_force_overgen.sh"
echo "[$(date '+%H:%M:%S')] Completed: v3-force-overgen"
echo ""

echo "========================================================================"
echo "[$(date '+%H:%M:%S')] Bird All completed!"
echo "========================================================================"
