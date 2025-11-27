#!/bin/bash
# Run All Groups: Sequential execution of Group 1-4
# 支持 rsa / v2 / v3 版本
#
# 用法:
#   bash run_all.sh                    # 默认运行 rsa 和 v3 两个版本
#   bash run_all.sh rsa                # 只运行 rsa 版本
#   bash run_all.sh v2 v3              # 运行 v2 和 v3
#   bash run_all.sh rsa v2 v3          # 运行全部三个版本
#
# 环境变量:
#   DELAY=300 bash run_all.sh          # 延迟 300 秒后开始第一个任务
#   LIMIT=50 bash run_all.sh           # 设置样本数量（默认 100）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIMIT=${LIMIT:-100}
DELAY=${DELAY:-4800}
PID_FILE="/tmp/run_all_pids_$$"

# 解析版本参数
if [ $# -eq 0 ]; then
    VERSIONS=("rsa" "v3")
else
    VERSIONS=("$@")
fi

echo "========================================================================"
echo "Run All Groups - Test Time Scaling Experiments"
echo "========================================================================"
echo "Versions: ${VERSIONS[*]}"
echo "Limit: ${LIMIT}"
echo "Delay: ${DELAY}s"
echo "Groups: 1 -> 2 -> 3 -> 4 (sequential)"
echo "========================================================================"
echo ""

# 全局延时（只在开始时执行一次）
if [ "$DELAY" -gt 0 ]; then
    echo "Waiting ${DELAY} seconds before starting..."
    sleep "$DELAY"
    echo "Delay completed, starting experiments..."
    echo ""
fi

# 等待 PID 文件中的所有进程完成
wait_for_pids() {
    if [ ! -f "$PID_FILE" ]; then
        return
    fi

    echo "Waiting for jobs to complete..."
    while read -r pid; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            echo "  Waiting for PID $pid..."
            tail --pid=$pid -f /dev/null 2>/dev/null || true
        fi
    done < "$PID_FILE"

    rm -f "$PID_FILE"
    echo "All jobs completed!"
    echo ""
}

# 运行单个 group
run_group() {
    local group=$1
    local version=$2

    echo "========================================================================"
    echo "Starting Group ${group} with VERSION=${version} LIMIT=${LIMIT}"
    echo "========================================================================"

    # 运行 group 脚本并提取 PID
    VERSION=$version LIMIT=$LIMIT bash "${SCRIPT_DIR}/run_group${group}.sh" | tee /dev/stderr | grep -oP 'PID: \K\d+' > "$PID_FILE"

    # 等待该组完成
    wait_for_pids
}

# 主循环：对每个版本，顺序运行 Group 1-4
for version in "${VERSIONS[@]}"; do
    echo ""
    echo "########################################################################"
    echo "# Starting VERSION=${version}"
    echo "########################################################################"
    echo ""

    for group in 1 2 3 4; do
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
