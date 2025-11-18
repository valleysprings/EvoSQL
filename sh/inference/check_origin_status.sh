#!/bin/bash
# ============================================================================
# Check Status of All Origin Model Inference Jobs
# ============================================================================
# This script checks the status of all origin model inference processes
# and shows GPU utilization.
# ============================================================================

echo "============================================================================"
echo "Origin Model Inference Status Check"
echo "============================================================================"
echo ""

# Check for running inference processes
echo "📊 Running Inference Processes:"
echo "============================================================================"
INFERENCE_PROCS=$(ps aux | grep "inference_dp.py" | grep -v grep)
if [ -z "$INFERENCE_PROCS" ]; then
    echo "❌ No inference processes currently running"
else
    echo "$INFERENCE_PROCS" | awk '{printf "PID: %-7s User: %-10s CPU: %-5s MEM: %-5s Command: %s\n", $2, $1, $3"%", $4"%", substr($0, index($0,$11))}'
fi
echo ""

# Count running processes
PROC_COUNT=$(echo "$INFERENCE_PROCS" | wc -l)
if [ ! -z "$INFERENCE_PROCS" ]; then
    echo "Total inference processes: $PROC_COUNT"
    echo ""
fi

# Check GPU status
echo "🎮 GPU Status:"
echo "============================================================================"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | \
    awk -F', ' '{printf "GPU %s: %-20s | Util: %3s%% | Mem: %5s/%5s MB | Temp: %2s°C\n", $1, $2, $3, $4, $5, $6}'
else
    echo "❌ nvidia-smi not found"
fi
echo ""

# Check latest logs
echo "📝 Latest Log Files:"
echo "============================================================================"
LOG_DIR="logs/inference/origin"
if [ -d "$LOG_DIR" ]; then
    echo "Recent logs in $LOG_DIR:"
    ls -lht $LOG_DIR/*.log 2>/dev/null | head -8 | awk '{printf "  %s %s %6s %s\n", $6, $7, $5, $9}'
    echo ""
    echo "Monitor all logs:"
    echo "  tail -f $LOG_DIR/*.log"
else
    echo "❌ Log directory not found: $LOG_DIR"
fi
echo ""

# Check results
echo "📁 Generated Results:"
echo "============================================================================"
RESULTS_DIR="results"
if [ -d "$RESULTS_DIR" ]; then
    ORIGIN_RESULTS=$(ls -lht $RESULTS_DIR/*_origin-generated_sql.json 2>/dev/null | head -10)
    if [ -z "$ORIGIN_RESULTS" ]; then
        echo "❌ No origin model results found yet"
    else
        echo "Recent origin model results:"
        echo "$ORIGIN_RESULTS" | awk '{printf "  %s %s %6s %s\n", $6, $7, $5, $9}'
    fi
else
    echo "❌ Results directory not found: $RESULTS_DIR"
fi
echo ""

echo "============================================================================"
echo "Useful Commands:"
echo "============================================================================"
echo "Kill all inference processes:"
echo "  pkill -f inference_dp.py"
echo ""
echo "Monitor specific model log:"
echo "  tail -f logs/inference/origin/qwen3B_origin_*.log"
echo ""
echo "Watch GPU usage continuously:"
echo "  watch -n 1 nvidia-smi"
echo "============================================================================"
