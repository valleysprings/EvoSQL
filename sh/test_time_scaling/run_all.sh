#!/bin/bash
# Run All Groups: Sequential execution of Group 1-6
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
LIMIT=${LIMIT:-999999}
DELAY=${DELAY:-0}

# 解析版本参数
if [ $# -eq 0 ]; then
    VERSIONS=("v1" "v2" "v3")
else
    VERSIONS=("$@")
fi

echo "========================================================================"
echo "Run All Groups - Test Time Scaling Experiments"
echo "========================================================================"
echo "Versions: ${VERSIONS[*]}"
echo "Limit: ${LIMIT}"
echo "Delay: ${DELAY}s (initial wait before starting)"
echo "Groups: 1 -> 2 -> 3 -> 4 -> 5 -> 6 (sequential, each waits for completion)"
echo "========================================================================"
echo ""

# 全局延时（只在开始时执行一次）
if [ "$DELAY" -gt 0 ]; then
    echo "Waiting ${DELAY} seconds before starting..."
    sleep "$DELAY"
    echo "Delay completed, starting experiments..."
    echo ""
fi

# 运行单个 group (run_group*.sh 会自己 wait 所有子任务完成)
run_group() {
    local group=$1
    local version=$2

    echo "========================================================================"
    echo "Starting Group ${group} with VERSION=${version} LIMIT=${LIMIT}"
    echo "========================================================================"

    # run_group*.sh 内部会 wait 所有后台任务完成才返回
    VERSION=$version LIMIT=$LIMIT DELAY=0 bash "${SCRIPT_DIR}/run_group${group}.sh"
}

# 主循环：对每个版本，顺序运行 Group 1-4
for version in "${VERSIONS[@]}"; do
    echo ""
    echo "########################################################################"
    echo "# Starting VERSION=${version}"
    echo "########################################################################"
    echo ""

    for group in 1 2 3 4 5 6; do
        run_group $group $version
    done

    echo ""
    echo "########################################################################"
    echo "# VERSION=${version} completed!"
    echo "########################################################################"
    echo ""
done

echo ""
echo "========================================================================"
echo "All experiments completed!"
echo "========================================================================"
echo ""
echo "Results are in:"
for version in "${VERSIONS[@]}"; do
    echo "  logs/test_time_scaling/${version}/"
done
echo ""
