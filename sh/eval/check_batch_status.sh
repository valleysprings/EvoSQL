#!/bin/bash
# ============================================================================
# Check Batch Evaluation Status
# ============================================================================
# Quick status check for batch evaluation scripts
# ============================================================================

PROJECT_ROOT="/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2"
LOG_DIR="$PROJECT_ROOT/logs/batch_eval"

echo "================================================================================"
echo "Batch Evaluation Status Check"
echo "================================================================================"
echo ""

# Check if log directory exists
if [ ! -d "$LOG_DIR" ]; then
    echo "Log directory not found: $LOG_DIR"
    echo "Run the batch scripts first to create logs."
    exit 0
fi

# Function to check progress
check_progress() {
    local dataset=$1
    local progress_file="$LOG_DIR/${dataset}_progress.txt"
    local batch_log="$LOG_DIR/${dataset}_batch.log"

    echo "--------------------------------------------------------------------------------"
    echo "${dataset^^} Evaluation Status"
    echo "--------------------------------------------------------------------------------"

    if [ -f "$progress_file" ]; then
        current_batch=$(cat "$progress_file")
        echo "Status: RUNNING"
        echo "Current batch: $current_batch"
    elif [ -f "$batch_log" ]; then
        if grep -q "All ${dataset^^} Evaluations Completed!" "$batch_log" 2>/dev/null; then
            echo "Status: COMPLETED"
        else
            echo "Status: NOT STARTED or COMPLETED"
        fi
    else
        echo "Status: NOT STARTED"
    fi

    # Check running processes
    running_count=$(ps aux | grep "evaluation_${dataset}_post.py" | grep -v grep | wc -l)
    echo "Running tasks: $running_count"

    # Check log file
    if [ -f "$batch_log" ]; then
        echo "Main log: $batch_log"
        last_line=$(tail -1 "$batch_log" 2>/dev/null)
        echo "Last log entry: $last_line"

        # Count completed batches
        completed=$(grep -c "Batch .* completed" "$batch_log" 2>/dev/null)
        echo "Completed batches: $completed"

        # Count warnings
        warnings=$(grep -c "WARNING" "$batch_log" 2>/dev/null)
        if [ $warnings -gt 0 ]; then
            echo "Warnings: $warnings (check log for details)"
        fi
    fi

    echo ""
}

# Check BIRD status
check_progress "bird"

# Check SPIDER status
check_progress "spider"

# List individual batch logs
echo "--------------------------------------------------------------------------------"
echo "Individual Batch Logs"
echo "--------------------------------------------------------------------------------"
if ls "$LOG_DIR"/*.batch.log >/dev/null 2>&1; then
    echo "Total batch logs: $(ls "$LOG_DIR"/*.batch.log | wc -l)"
    echo ""
    echo "Recent logs (last 5):"
    ls -lt "$LOG_DIR"/*.batch.log | head -5 | awk '{print $9, "("$6, $7, $8")"}'
else
    echo "No batch logs found yet."
fi

echo ""
echo "================================================================================"
echo "Monitoring Commands"
echo "================================================================================"
echo "View BIRD progress:   tail -f $LOG_DIR/bird_batch.log"
echo "View SPIDER progress: tail -f $LOG_DIR/spider_batch.log"
echo "Check running tasks:  ps aux | grep 'evaluation_.*_post.py'"
echo "================================================================================"
