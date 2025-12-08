#!/bin/bash
# ============================================================
# Common Configuration for One-Pass Inference Experiments
# ============================================================
# All experiment scripts should source this file
#
# Usage in experiment scripts:
#   source "$(dirname "${BASH_SOURCE[0]}")/../../../common_config.sh"
# ============================================================

# ============================================================
# COMMON PARAMETERS
# ============================================================
LIMIT=${LIMIT:-0}          # Sample limit (0 = full dataset)
GPU_IDS=${GPU_IDS:-"0,1"}  # GPU IDs for data parallel
DELAY=${DELAY:-0}          # Delay start in seconds

# Calculate NUM_GPUS from GPU_IDS
NUM_GPUS=$(echo $GPU_IDS | tr "," "\n" | wc -l)

# Export for child processes
export LIMIT GPU_IDS NUM_GPUS DELAY

# ============================================================
# HELPER FUNCTIONS
# ============================================================

# Get output prefix based on LIMIT
get_limit_prefix() {
    if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
        echo "limit${LIMIT}/"
    else
        echo "full/"
    fi
}

# Get LIMIT argument for inference
get_limit_arg() {
    if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
        echo "--limit $LIMIT"
    else
        echo ""
    fi
}

# Print configuration header
print_config() {
    local model_name=${1:-"unknown"}
    local algo_name=${2:-"unknown"}
    local dataset=${3:-"unknown"}

    echo "========================================================================"
    echo "Model: ${model_name} | Algorithm: ${algo_name}"
    echo "Dataset: ${dataset}"
    echo "Sample Limit: ${LIMIT} (0 = full dataset)"
    echo "GPU IDs: ${GPU_IDS} (${NUM_GPUS} GPUs)"
    if [ -n "$LIMIT_PREFIX" ]; then
        echo "Output Prefix: ${LIMIT_PREFIX}"
    fi
    echo "========================================================================"
}

# Export LIMIT_PREFIX for use in scripts
LIMIT_PREFIX=$(get_limit_prefix)
export LIMIT_PREFIX

# ============================================================
# PRINT LOADED MESSAGE
# ============================================================
if [ -n "$VERBOSE" ]; then
    echo "[common_config] LIMIT=${LIMIT}, GPU_IDS=${GPU_IDS}, NUM_GPUS=${NUM_GPUS}"
fi
