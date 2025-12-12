#!/bin/bash
# 分析单个checkpoint的verifier性能
# 用法: bash sh/debug/analyze_single_checkpoint.sh <checkpoint_path>
#
# 示例:
#   bash sh/debug/analyze_single_checkpoint.sh eval_tmp/inference/limit200/v3/qwen3-30b/origin/bird/M1/checkpoints/iter_0.pkl
#   bash sh/debug/analyze_single_checkpoint.sh eval_tmp/inference/limit200/v3-overgen/qwen3-4b/dapo/bird/M1/checkpoints/iter_0.pkl

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

# 设置 PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/src/self-evolve:$PROJECT_ROOT/src:$PYTHONPATH"

# 默认参数
CHECKPOINT=${1:-""}
TIMEOUT=${2:-30}
NO_EVAL=${3:-""}

if [ -z "$CHECKPOINT" ]; then
    echo "用法: $0 <checkpoint_path> [timeout] [--no-eval]"
    echo ""
    echo "参数:"
    echo "  checkpoint_path  checkpoint文件路径 (必需)"
    echo "  timeout          SQL执行超时时间，默认30秒"
    echo "  --no-eval        跳过SQL执行评估 (更快但不准确)"
    echo ""
    echo "示例:"
    echo "  $0 eval_tmp/inference/limit200/v3/qwen3-30b/origin/bird/M1/checkpoints/iter_0.pkl"
    echo "  $0 eval_tmp/inference/limit200/v3/qwen3-30b/origin/bird/M1/checkpoints/iter_0.pkl 60"
    echo "  $0 eval_tmp/inference/limit200/v3/qwen3-30b/origin/bird/M1/checkpoints/iter_0.pkl 30 --no-eval"
    exit 1
fi

if [ ! -f "$CHECKPOINT" ]; then
    echo "错误: checkpoint文件不存在: $CHECKPOINT"
    exit 1
fi

echo "=========================================="
echo "分析checkpoint: $CHECKPOINT"
echo "=========================================="

EXTRA_ARGS=""
if [ "$NO_EVAL" == "--no-eval" ] || [ "$TIMEOUT" == "--no-eval" ]; then
    EXTRA_ARGS="--no-eval"
    echo "模式: 跳过SQL评估"
fi

python -m debug.checkpoint_analyzer \
    --checkpoint "$CHECKPOINT" \
    --timeout "$TIMEOUT" \
    $EXTRA_ARGS
