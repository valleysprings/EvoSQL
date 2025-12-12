#!/bin/bash
# Batch Prompt Optimization Runner
#
# Usage:
#   bash sh/multi-turn/prompt_opt/run_prompt_optimization.sh [CONFIG]
#
# Configs:
#   v3-quick    - Quick V3 scorer with bootstrap (default)
#   v3-all      - All V3 components + all optimizers
#   v3-scorer   - V3 scorer with all optimizers
#   v3-mutators - V3 mutators optimization
#   v2-all      - V2 components
#   v1-all      - V1 components
#   all         - Everything
#   compare     - Compare optimizers on V3 scorer
#
# Environment Variables:
#   VLLM_URL    - vLLM server URL (default: http://localhost:8000/v1)
#   MODEL       - Model name (default: Qwen/Qwen2.5-7B-Instruct)
#   GPU_IDS     - GPU IDs (default: 0)
#
# Examples:
#   bash sh/multi-turn/prompt_opt/run_prompt_optimization.sh v3-quick
#   VLLM_URL=http://localhost:8001/v1 bash sh/multi-turn/prompt_opt/run_prompt_optimization.sh v3-all

set -e

# ============================================================
# Configuration
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

CONFIG="${1:-v3-quick}"
GPU_IDS="${GPU_IDS:-0}"
VLLM_URL="${VLLM_URL:-http://localhost:8000/v1}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"

export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/src/self-evolve:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"

echo ""
echo "========================================================================"
echo "Batch Prompt Optimization"
echo "========================================================================"
echo "Config:   $CONFIG"
echo "GPU IDs:  $GPU_IDS"
echo "vLLM:     $VLLM_URL"
echo "Model:    $MODEL"
echo "========================================================================"
echo ""

# ============================================================
# Helper Function - calls Python launcher
# ============================================================
run_opt() {
    local version=$1
    local component=$2
    local optimizer=$3

    echo ""
    echo "────────────────────────────────────────────────────────────"
    echo "Running: version=$version, component=$component, optimizer=$optimizer"
    echo "────────────────────────────────────────────────────────────"

    cd "$PROJECT_ROOT"
    python -m src.dspy_modules.optimize \
        --version "$version" \
        --component "$component" \
        --optimizer "$optimizer" \
        --model "$MODEL" \
        --vllm-url "$VLLM_URL"
}

# ============================================================
# Run Configurations
# ============================================================
case "$CONFIG" in
    v3-quick)
        run_opt "v3" "scorer" "bootstrap"
        ;;

    v3-all)
        for optimizer in bootstrap mipro; do
            for component in scorer selector mutators; do
                run_opt "v3" "$component" "$optimizer"
            done
        done
        ;;

    v3-scorer)
        for optimizer in bootstrap mipro copro; do
            run_opt "v3" "scorer" "$optimizer"
        done
        ;;

    v3-mutators)
        for optimizer in bootstrap mipro; do
            run_opt "v3" "mutators" "$optimizer"
        done
        ;;

    v2-all)
        for optimizer in bootstrap mipro; do
            run_opt "v2" "all" "$optimizer"
        done
        ;;

    v1-all)
        for optimizer in bootstrap mipro; do
            run_opt "v1" "all" "$optimizer"
        done
        ;;

    all)
        for version in v1 v2 v3; do
            for optimizer in bootstrap mipro; do
                run_opt "$version" "all" "$optimizer"
            done
        done
        ;;

    compare)
        echo "Comparing optimizers on V3 Scorer..."
        for optimizer in bootstrap mipro copro; do
            run_opt "v3" "scorer" "$optimizer"
        done
        ;;

    *)
        echo "Unknown config: $CONFIG"
        echo ""
        echo "Available configs:"
        echo "  v3-quick    - Quick V3 scorer (default)"
        echo "  v3-all      - All V3 components"
        echo "  v3-scorer   - V3 scorer with all optimizers"
        echo "  v3-mutators - V3 mutators"
        echo "  v2-all      - V2 components"
        echo "  v1-all      - V1 components"
        echo "  all         - Everything"
        echo "  compare     - Compare optimizers"
        exit 1
        ;;
esac

echo ""
echo "========================================================================"
echo "Done! Check: src/dspy_modules/optimized/"
echo "========================================================================"
