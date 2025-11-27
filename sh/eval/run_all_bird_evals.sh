#!/bin/bash
# ============================================================================
# Batch Evaluation for All BIRD Models
# ============================================================================
# Runs all BIRD evaluation scripts in batches of 8 parallel jobs
# Waits 1 hour between batches to manage system resources
# ============================================================================

# ============================================================================
# Configuration
# ============================================================================
BATCH_SIZE=8
WAIT_TIME=3600  # 1 hour in seconds
PROJECT_ROOT="/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2"
LOG_DIR="$PROJECT_ROOT/logs/batch_eval"
PROGRESS_FILE="$LOG_DIR/bird_progress.txt"

mkdir -p $LOG_DIR

# ============================================================================
# BIRD Evaluation Scripts (excluding templates)
# ============================================================================
BIRD_SCRIPTS=(
    "sh/eval/script/origin/eval_bird-gptoss20b-origin.sh"
    "sh/eval/script/origin/eval_bird-omni7B-origin.sh"
    "sh/eval/script/origin/eval_bird-qwen3-30b-origin.sh"
    "sh/eval/script/origin/eval_bird-qwen3-4b-origin.sh"
    "sh/eval/script/origin/eval_bird-qwen3B-origin.sh"
    "sh/eval/script/origin/eval_bird-qwen7B-origin.sh"
    "sh/eval/script/origin/eval_bird-sql3B-origin.sh"
    "sh/eval/script/origin/eval_bird-sql7B-origin.sh"
    "sh/eval/script/qwen3-30b/eval_bird-qwen3-30b-dapo-step15.sh"
    "sh/eval/script/qwen3-30b/eval_bird-qwen3-30b-dapo-step30.sh"
    "sh/eval/script/qwen3-30b/eval_bird-qwen3-30b-drgrpo-step15.sh"
    "sh/eval/script/qwen3-30b/eval_bird-qwen3-30b-drgrpo-step30.sh"
    "sh/eval/script/qwen3-30b/eval_bird-qwen3-30b-grpo-step15.sh"
    "sh/eval/script/qwen3-30b/eval_bird-qwen3-30b-grpo-step30.sh"
    "sh/eval/script/qwen3-4b/eval_bird-qwen3-4b-dapo-step15.sh"
    "sh/eval/script/qwen3-4b/eval_bird-qwen3-4b-dapo-step30.sh"
    "sh/eval/script/qwen3-4b/eval_bird-qwen3-4b-drgrpo-step15.sh"
    "sh/eval/script/qwen3-4b/eval_bird-qwen3-4b-drgrpo-step30.sh"
    "sh/eval/script/qwen3-4b/eval_bird-qwen3-4b-drgrpo-step90.sh"
    "sh/eval/script/qwen3-4b/eval_bird-qwen3-4b-grpo-step15.sh"
    "sh/eval/script/qwen3-4b/eval_bird-qwen3-4b-grpo-step30.sh"
    "sh/eval/script/qwen3-4b/eval_bird-qwen3-4b-grpo-step90.sh"
    "sh/eval/script/qwen3b/eval_bird-qwen3b-dapo-step15.sh"
    "sh/eval/script/qwen3b/eval_bird-qwen3b-dapo-step30.sh"
    "sh/eval/script/qwen3b/eval_bird-qwen3B-drgrpo-step15.sh"
    "sh/eval/script/qwen3b/eval_bird-qwen3B-drgrpo-step30.sh"
    "sh/eval/script/qwen3b/eval_bird-qwen3B-drgrpo-step90.sh"
    "sh/eval/script/qwen3b/eval_bird-qwen3B-grpo-step15.sh"
    "sh/eval/script/qwen3b/eval_bird-qwen3B-grpo-step30.sh"
    "sh/eval/script/qwen3b/eval_bird-qwen3B-grpo-step90.sh"
    "sh/eval/script/qwen7b/eval_bird-qwen7b-dapo-step15.sh"
    "sh/eval/script/qwen7b/eval_bird-qwen7b-dapo-step30.sh"
    "sh/eval/script/qwen7b/eval_bird-qwen7B-drgrpo-step15.sh"
    "sh/eval/script/qwen7b/eval_bird-qwen7B-drgrpo-step30.sh"
    "sh/eval/script/qwen7b/eval_bird-qwen7B-drgrpo-step90.sh"
    "sh/eval/script/qwen7b/eval_bird-qwen7B-grpo-step15.sh"
    "sh/eval/script/qwen7b/eval_bird-qwen7B-grpo-step30.sh"
    "sh/eval/script/qwen7b/eval_bird-qwen7B-grpo-step90.sh"
)

TOTAL_SCRIPTS=${#BIRD_SCRIPTS[@]}
TOTAL_BATCHES=$(( (TOTAL_SCRIPTS + BATCH_SIZE - 1) / BATCH_SIZE ))

# ============================================================================
# Helper Functions
# ============================================================================
log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_DIR/bird_batch.log"
}

save_progress() {
    echo "$1" > "$PROGRESS_FILE"
}

load_progress() {
    if [ -f "$PROGRESS_FILE" ]; then
        cat "$PROGRESS_FILE"
    else
        echo "0"
    fi
}

# ============================================================================
# Main Execution
# ============================================================================
cd "$PROJECT_ROOT" || exit 1

START_BATCH=$(load_progress)

log_message "================================================================================"
log_message "BIRD Batch Evaluation Started"
log_message "================================================================================"
log_message "Total scripts: $TOTAL_SCRIPTS"
log_message "Batch size: $BATCH_SIZE"
log_message "Total batches: $TOTAL_BATCHES"
log_message "Starting from batch: $((START_BATCH + 1))"
log_message "Wait time between batches: $WAIT_TIME seconds (1 hour)"
log_message "================================================================================"

for ((batch=START_BATCH; batch<TOTAL_BATCHES; batch++)); do
    start_idx=$((batch * BATCH_SIZE))
    end_idx=$((start_idx + BATCH_SIZE))

    if [ $end_idx -gt $TOTAL_SCRIPTS ]; then
        end_idx=$TOTAL_SCRIPTS
    fi

    current_batch=$((batch + 1))

    log_message ""
    log_message "================================================================================"
    log_message "Batch $current_batch/$TOTAL_BATCHES"
    log_message "================================================================================"
    log_message "Running scripts $((start_idx + 1)) to $end_idx"
    log_message "--------------------------------------------------------------------------------"

    # Launch scripts in current batch
    pids=()
    for ((i=start_idx; i<end_idx; i++)); do
        script="${BIRD_SCRIPTS[$i]}"
        script_name=$(basename "$script")

        log_message "[$((i + 1))/$TOTAL_SCRIPTS] Launching: $script_name"

        bash "$script" > "$LOG_DIR/${script_name%.sh}.batch.log" 2>&1 &
        pid=$!
        pids+=($pid)

        log_message "  PID: $pid"
    done

    log_message "--------------------------------------------------------------------------------"
    log_message "Batch $current_batch launched with ${#pids[@]} jobs"
    log_message "PIDs: ${pids[*]}"
    log_message "--------------------------------------------------------------------------------"

    # Wait for all jobs in current batch to complete
    log_message "Waiting for batch $current_batch to complete..."

    for pid in "${pids[@]}"; do
        wait $pid
        exit_code=$?
        if [ $exit_code -eq 0 ]; then
            log_message "  PID $pid completed successfully"
        else
            log_message "  WARNING: PID $pid exited with code $exit_code"
        fi
    done

    # Save progress
    next_batch=$((batch + 1))
    save_progress "$next_batch"

    log_message "--------------------------------------------------------------------------------"
    log_message "Batch $current_batch completed"
    log_message "Progress: $current_batch/$TOTAL_BATCHES batches completed"
    log_message "================================================================================"

    # Wait before next batch (except for the last batch)
    if [ $next_batch -lt $TOTAL_BATCHES ]; then
        log_message ""
        log_message "Waiting $WAIT_TIME seconds (1 hour) before next batch..."
        log_message "Next batch will start at: $(date -d "+1 hour" '+%Y-%m-%d %H:%M:%S')"
        log_message ""

        sleep $WAIT_TIME
    fi
done

# Cleanup progress file on completion
rm -f "$PROGRESS_FILE"

log_message ""
log_message "================================================================================"
log_message "All BIRD Evaluations Completed!"
log_message "================================================================================"
log_message "Total scripts executed: $TOTAL_SCRIPTS"
log_message "Total batches: $TOTAL_BATCHES"
log_message "Main log: $LOG_DIR/bird_batch.log"
log_message "Individual logs: $LOG_DIR/eval_bird-*.batch.log"
log_message "================================================================================"
