#!/bin/bash
# ============================================================================
# Run All Origin Model Inference in Parallel
# ============================================================================
# This script launches inference for all 8 origin models simultaneously.
# Each model uses a dedicated GPU (0-7) to avoid conflicts.
#
# Output logs: logs/inference/origin/
# Results: results/*-dp-{model}_origin-generated_sql.json
# ============================================================================

# Create log directory
LOG_DIR="logs/inference/origin"
mkdir -p $LOG_DIR

TIMESTAMP=$(date +'%Y%m%d-%H%M%S')

echo "============================================================================"
echo "Starting Inference for All Origin Models"
echo "============================================================================"
echo "Timestamp: $TIMESTAMP"
echo "Log directory: $LOG_DIR"
echo ""
echo "Models and GPU allocation:"
echo "  qwen3B      -> GPU 0"
echo "  qwen7B      -> GPU 1"
echo "  qwen3_30b   -> GPU 2"
echo "  qwen3_4b    -> GPU 3"
echo "  omni7B      -> GPU 4"
echo "  sql3B       -> GPU 5"
echo "  sql7B       -> GPU 6"
echo "  gptoss20b   -> GPU 7"
echo "============================================================================"
echo ""

# Launch all origin model inference scripts in background
echo "Launching qwen3B inference..."
nohup bash sh/inference/qwen3B/qwen3B_origin_inference.sh \
    >> $LOG_DIR/qwen3B_origin_${TIMESTAMP}.log 2>&1 &
PID_QWEN3B=$!
echo "  PID: $PID_QWEN3B | Log: $LOG_DIR/qwen3B_origin_${TIMESTAMP}.log"

echo "Launching qwen7B inference..."
nohup bash sh/inference/qwen7B/qwen7B_origin_inference.sh \
    >> $LOG_DIR/qwen7B_origin_${TIMESTAMP}.log 2>&1 &
PID_QWEN7B=$!
echo "  PID: $PID_QWEN7B | Log: $LOG_DIR/qwen7B_origin_${TIMESTAMP}.log"

echo "Launching qwen3_30b inference..."
nohup bash sh/inference/qwen3_30b/qwen3_30b_origin_inference.sh \
    >> $LOG_DIR/qwen3_30b_origin_${TIMESTAMP}.log 2>&1 &
PID_QWEN3_30B=$!
echo "  PID: $PID_QWEN3_30B | Log: $LOG_DIR/qwen3_30b_origin_${TIMESTAMP}.log"

echo "Launching qwen3_4b inference..."
nohup bash sh/inference/qwen3_4b/qwen3_4b_origin_inference.sh \
    >> $LOG_DIR/qwen3_4b_origin_${TIMESTAMP}.log 2>&1 &
PID_QWEN3_4B=$!
echo "  PID: $PID_QWEN3_4B | Log: $LOG_DIR/qwen3_4b_origin_${TIMESTAMP}.log"

echo "Launching omni7B inference..."
nohup bash sh/inference/omni7B/omni7B_origin_inference.sh \
    >> $LOG_DIR/omni7B_origin_${TIMESTAMP}.log 2>&1 &
PID_OMNI7B=$!
echo "  PID: $PID_OMNI7B | Log: $LOG_DIR/omni7B_origin_${TIMESTAMP}.log"

echo "Launching sql3B inference..."
nohup bash sh/inference/sql3B/sql3B_origin_inference.sh \
    >> $LOG_DIR/sql3B_origin_${TIMESTAMP}.log 2>&1 &
PID_SQL3B=$!
echo "  PID: $PID_SQL3B | Log: $LOG_DIR/sql3B_origin_${TIMESTAMP}.log"

echo "Launching sql7B inference..."
nohup bash sh/inference/sql7B/sql7B_origin_inference.sh \
    >> $LOG_DIR/sql7B_origin_${TIMESTAMP}.log 2>&1 &
PID_SQL7B=$!
echo "  PID: $PID_SQL7B | Log: $LOG_DIR/sql7B_origin_${TIMESTAMP}.log"

echo "Launching gptoss20b inference..."
nohup bash sh/inference/gptoss20b/gptoss20b_origin_inference.sh \
    >> $LOG_DIR/gptoss20b_origin_${TIMESTAMP}.log 2>&1 &
PID_GPTOSS20B=$!
echo "  PID: $PID_GPTOSS20B | Log: $LOG_DIR/gptoss20b_origin_${TIMESTAMP}.log"

echo ""
echo "============================================================================"
echo "✅ All 8 origin model inference jobs launched successfully!"
echo "============================================================================"
echo ""
echo "Process IDs:"
echo "  qwen3B:      $PID_QWEN3B"
echo "  qwen7B:      $PID_QWEN7B"
echo "  qwen3_30b:   $PID_QWEN3_30B"
echo "  qwen3_4b:    $PID_QWEN3_4B"
echo "  omni7B:      $PID_OMNI7B"
echo "  sql3B:       $PID_SQL3B"
echo "  sql7B:       $PID_SQL7B"
echo "  gptoss20b:   $PID_GPTOSS20B"
echo ""
echo "Monitor logs:"
echo "  tail -f $LOG_DIR/qwen3B_origin_${TIMESTAMP}.log"
echo "  tail -f $LOG_DIR/qwen7B_origin_${TIMESTAMP}.log"
echo "  tail -f $LOG_DIR/qwen3_30b_origin_${TIMESTAMP}.log"
echo "  tail -f $LOG_DIR/qwen3_4b_origin_${TIMESTAMP}.log"
echo "  tail -f $LOG_DIR/omni7B_origin_${TIMESTAMP}.log"
echo "  tail -f $LOG_DIR/sql3B_origin_${TIMESTAMP}.log"
echo "  tail -f $LOG_DIR/sql7B_origin_${TIMESTAMP}.log"
echo "  tail -f $LOG_DIR/gptoss20b_origin_${TIMESTAMP}.log"
echo ""
echo "Check all running processes:"
echo "  ps aux | grep inference_dp.py | grep -v grep"
echo ""
echo "Monitor GPU usage:"
echo "  watch -n 1 nvidia-smi"
echo ""
echo "Check if all jobs are still running:"
echo "  ps -p $PID_QWEN3B,$PID_QWEN7B,$PID_QWEN3_30B,$PID_QWEN3_4B,$PID_OMNI7B,$PID_SQL3B,$PID_SQL7B,$PID_GPTOSS20B"
echo "============================================================================"
