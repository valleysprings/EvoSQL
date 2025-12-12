#!/bin/bash
# Analyze debug.jsonl logs from on-the-fly debugging
#
# This script analyzes the debug logs to understand verifier false positive patterns.
# It reads from: logs/debug/{prefix}/{version}/{dataset}/{training}/{model}/debug.jsonl
#
# Usage:
#   ./analyze_debug_logs.sh                         # Analyze all available logs
#   ./analyze_debug_logs.sh --prefix limit200      # Analyze only limit200 logs
#   ./analyze_debug_logs.sh --compare              # Compare across models
#   ./analyze_debug_logs.sh --model qwen3-4b       # Analyze single model

set -e
cd "$(dirname "$0")/../../../.."

# Environment defaults
LIMIT=${LIMIT:-200}
PREFIX=${PREFIX:-"limit${LIMIT}"}
VERSION=${VERSION:-"v3"}
DATASET=${DATASET:-"bird"}
TRAINING=${TRAINING:-"origin"}
MODEL=""
COMPARE_MODE=false
OUTPUT_DIR="logs/debug/analysis"
VERBOSE=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --prefix)
            PREFIX="$2"
            shift 2
            ;;
        --version)
            VERSION="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --training)
            TRAINING="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --compare)
            COMPARE_MODE=true
            shift
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -v|--verbose)
            VERBOSE="-v"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --prefix PREFIX      Limit prefix (default: limit200)"
            echo "  --version VERSION    Algorithm version (default: v3)"
            echo "  --dataset DATASET    Dataset name (default: bird)"
            echo "  --training TRAINING  Training method (default: origin)"
            echo "  --model MODEL        Specific model (default: all)"
            echo "  --compare            Compare mode across models"
            echo "  --output DIR         Output directory for reports"
            echo "  -v, --verbose        Show detailed examples"
            echo "  -h, --help           Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Setup
export PYTHONPATH="$PWD/src:$PWD/src/self-evolve:$PYTHONPATH"

# Python script paths
PY_SCRIPT="$PWD/src/debug/analyze_debug_log.py"
PY_COMPLEXITY="$PWD/src/debug/sql_complexity.py"

# Function to run SQL complexity analysis on comparison JSON
run_complexity_analysis() {
    local json_file="$1"
    if [[ -f "$json_file" ]]; then
        echo ""
        echo "--- Running SQL Complexity Analysis (sqlglot) ---"
        python3 "$PY_COMPLEXITY" "$json_file" \
            -o "${json_file%.json}_complexity.json" 2>&1 | tail -50
    fi
}

# Output directory: logs/debug/analysis/{prefix}/{version}/{dataset}/
OUTPUT_DIR="logs/debug/analysis/${PREFIX}/${VERSION}/${DATASET}"
mkdir -p "$OUTPUT_DIR"

BASE_DIR="logs/debug/${PREFIX}/${VERSION}/${DATASET}"

echo "========================================"
echo "Debug Log Analysis"
echo "========================================"
echo "Base directory: $BASE_DIR"
echo "Training: $TRAINING"
echo "Compare mode: $COMPARE_MODE"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Find all debug.jsonl files
if [[ -n "$MODEL" ]]; then
    # Single model
    LOG_FILE="$BASE_DIR/$TRAINING/$MODEL/debug.jsonl"
    if [[ -f "$LOG_FILE" ]]; then
        echo "Analyzing: $LOG_FILE"
        python3 "$PY_SCRIPT" "$LOG_FILE" $VERBOSE \
            --output "$OUTPUT_DIR/${TRAINING}_${MODEL}.json"
    else
        echo "Error: Log file not found: $LOG_FILE"
        exit 1
    fi
elif $COMPARE_MODE; then
    # Compare all models in training
    LOG_FILES=()
    for model_dir in "$BASE_DIR/$TRAINING"/*/; do
        if [[ -d "$model_dir" ]]; then
            log_file="${model_dir}debug.jsonl"
            if [[ -f "$log_file" ]]; then
                LOG_FILES+=("$log_file")
            fi
        fi
    done

    if [[ ${#LOG_FILES[@]} -eq 0 ]]; then
        echo "No debug.jsonl files found in $BASE_DIR/$TRAINING/"
        exit 1
    fi

    echo "Found ${#LOG_FILES[@]} log files:"
    for f in "${LOG_FILES[@]}"; do
        echo "  - $f"
    done
    echo ""

    python3 "$PY_SCRIPT" "${LOG_FILES[@]}" --compare $VERBOSE \
        --output "$OUTPUT_DIR/${TRAINING}_comparison.json"

    # Run complexity analysis
    run_complexity_analysis "$OUTPUT_DIR/${TRAINING}_comparison.json"
else
    # Analyze all training methods
    for training_dir in "$BASE_DIR"/*/; do
        if [[ -d "$training_dir" ]]; then
            training_name=$(basename "$training_dir")
            echo ""
            echo "=== Training: $training_name ==="

            LOG_FILES=()
            for model_dir in "$training_dir"/*/; do
                if [[ -d "$model_dir" ]]; then
                    log_file="${model_dir}debug.jsonl"
                    if [[ -f "$log_file" ]]; then
                        LOG_FILES+=("$log_file")
                    fi
                fi
            done

            if [[ ${#LOG_FILES[@]} -gt 0 ]]; then
                echo "Found ${#LOG_FILES[@]} models"
                python3 "$PY_SCRIPT" "${LOG_FILES[@]}" --compare $VERBOSE \
                    --output "$OUTPUT_DIR/${training_name}_comparison.json"

                # Run complexity analysis
                run_complexity_analysis "$OUTPUT_DIR/${training_name}_comparison.json"
            fi
        fi
    done
fi

echo ""
echo "========================================"
echo "Analysis complete!"
echo "Output directory: $OUTPUT_DIR"
echo "========================================"
