#!/bin/bash
# Run All: Sequential execution of all dataset/model combinations
# 支持 v1 / v2 / v3 版本
#
# 用法:
#   bash run_all.sh                    # 默认运行全部三个版本
#   bash run_all.sh v1                 # 只运行 v1 版本
#   bash run_all.sh v2 v3              # 运行 v2 和 v3
#
# 环境变量:
#   DELAY=300 bash run_all.sh          # 延迟 300 秒后开始第一个任务
#   LIMIT=50 bash run_all.sh           # 设置样本数量（默认 100）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIMIT=${LIMIT:-100}
DELAY=${DELAY:-0}

# 解析版本参数
if [ $# -eq 0 ]; then
    VERSIONS=("v1" "v2" "v3")
else
    VERSIONS=("$@")
fi

echo "========================================================================"
echo "Run All - Test Time Scaling Experiments"
echo "========================================================================"
echo "Versions: ${VERSIONS[*]}"
echo "Limit: ${LIMIT}"
echo "Delay: ${DELAY}s"
echo "Structure: bird/spider-dev/spider-test × small/large"
echo "========================================================================"

# 全局延时
if [ "$DELAY" -gt 0 ]; then
    echo "Waiting ${DELAY} seconds before starting..."
    sleep "$DELAY"
fi

for version in "${VERSIONS[@]}"; do
    echo ""
    echo "########################################################################"
    echo "# VERSION=${version}"
    echo "########################################################################"

    # Bird
    echo "[$(date '+%H:%M:%S')] Starting: Bird Small"
    VERSION=$version LIMIT=$LIMIT bash "${SCRIPT_DIR}/bird/run_small.sh"
    echo "[$(date '+%H:%M:%S')] Starting: Bird Large"
    VERSION=$version LIMIT=$LIMIT bash "${SCRIPT_DIR}/bird/run_large.sh"

    # Spider-dev
    echo "[$(date '+%H:%M:%S')] Starting: Spider-dev Small"
    VERSION=$version LIMIT=$LIMIT bash "${SCRIPT_DIR}/spider-dev/run_small.sh"
    echo "[$(date '+%H:%M:%S')] Starting: Spider-dev Large"
    VERSION=$version LIMIT=$LIMIT bash "${SCRIPT_DIR}/spider-dev/run_large.sh"

    # Spider-test
    echo "[$(date '+%H:%M:%S')] Starting: Spider-test Small"
    VERSION=$version LIMIT=$LIMIT bash "${SCRIPT_DIR}/spider-test/run_small.sh"
    echo "[$(date '+%H:%M:%S')] Starting: Spider-test Large"
    VERSION=$version LIMIT=$LIMIT bash "${SCRIPT_DIR}/spider-test/run_large.sh"

    echo "[$(date '+%H:%M:%S')] VERSION=${version} completed!"
done

echo ""
echo "========================================================================"
echo "All experiments completed!"
echo "========================================================================"
