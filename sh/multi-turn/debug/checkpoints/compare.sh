#!/bin/bash
# 跨模型/方法checkpoint对比分析
# 用法: LIMIT=200 bash compare.sh [options]
#
# 自动发现并对比所有可用的checkpoint

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$PROJECT_ROOT"

# 设置 PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/src/self-evolve:$PROJECT_ROOT/src:$PYTHONPATH"

# 环境变量默认值
LIMIT=${LIMIT:-200}
BASE_DIR=${BASE_DIR:-"eval_tmp/inference/limit${LIMIT}"}
DATASET=${DATASET:-"bird"}
ITERATION=0
M=1
CONFIDENCE=8.0
TOP_K=1

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --base-dir)
            BASE_DIR="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --iteration)
            ITERATION="$2"
            shift 2
            ;;
        --M)
            M="$2"
            shift 2
            ;;
        --confidence)
            CONFIDENCE="$2"
            shift 2
            ;;
        --top-k)
            TOP_K="$2"
            shift 2
            ;;
        --filter-method)
            FILTER_METHOD="$2"
            shift 2
            ;;
        --filter-model)
            FILTER_MODEL="$2"
            shift 2
            ;;
        --filter-training)
            FILTER_TRAINING="$2"
            shift 2
            ;;
        --diff)
            DIFF="--diff"
            shift
            ;;
        --no-eval)
            NO_EVAL="--no-eval"
            shift
            ;;
        --output)
            OUTPUT="$2"
            shift 2
            ;;
        -h|--help)
            echo "跨模型/方法checkpoint对比分析"
            echo ""
            echo "用法: $0 [options]"
            echo ""
            echo "选项:"
            echo "  --base-dir DIR       checkpoint基础目录 (默认: eval_tmp/inference/limit200)"
            echo "  --dataset NAME       数据集名称 (默认: bird)"
            echo "  --iteration N        迭代次数 (默认: 0)"
            echo "  --M N                M值 (默认: 1)"
            echo "  --confidence THRESH  置信度阈值 (默认: 8.0)"
            echo "  --top-k K            每个问题只检查top-k个候选 (默认: 1, 最快)"
            echo "  --filter-method M    只包含指定method (如 v3, v3-overgen)"
            echo "  --filter-model M     只包含指定model (如 qwen3-30b)"
            echo "  --filter-training T  只包含指定training (如 origin, dapo)"
            echo "  --diff               生成差异分析报告"
            echo "  --no-eval            跳过SQL评估"
            echo "  --output FILE        输出JSON文件路径"
            echo ""
            echo "示例:"
            echo "  # 发现并对比所有checkpoint"
            echo "  $0"
            echo ""
            echo "  # 只对比v3-overgen方法"
            echo "  $0 --filter-method v3-overgen"
            echo ""
            echo "  # 对比特定模型的不同训练方法"
            echo "  $0 --filter-model qwen3-30b --diff"
            echo ""
            echo "  # 快速模式(不评估SQL)"
            echo "  $0 --no-eval"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "跨checkpoint对比分析"
echo "=========================================="
echo "Base dir: $BASE_DIR"
echo "Dataset: $DATASET"
echo "Iteration: $ITERATION, M: $M"
echo "Confidence threshold: $CONFIDENCE"
echo "Top-K: $TOP_K"
echo "=========================================="

# 构建参数
ARGS="--base-dir $BASE_DIR --dataset $DATASET --iteration $ITERATION --M $M"
ARGS="$ARGS --confidence $CONFIDENCE --top-k $TOP_K"

[ -n "$FILTER_METHOD" ] && ARGS="$ARGS --filter-method $FILTER_METHOD"
[ -n "$FILTER_MODEL" ] && ARGS="$ARGS --filter-model $FILTER_MODEL"
[ -n "$FILTER_TRAINING" ] && ARGS="$ARGS --filter-training $FILTER_TRAINING"
[ -n "$DIFF" ] && ARGS="$ARGS $DIFF"
[ -n "$NO_EVAL" ] && ARGS="$ARGS $NO_EVAL"
[ -n "$OUTPUT" ] && ARGS="$ARGS --output $OUTPUT"

python -m debug.cross_compare $ARGS
