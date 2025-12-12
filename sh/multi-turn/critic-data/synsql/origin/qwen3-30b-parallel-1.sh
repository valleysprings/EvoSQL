#!/bin/bash
# Parallel Critic Data Generation: SynSQL with qwen3-30b (Machine 1)
# 30b needs 2 GPUs per shard (tp_size=2)
# 8 GPUs per machine -> 4 shards per machine
# 2 machines -> 8 shards total
set -e

# ============================================================
# Force FULL dataset (override common_config default)
# ============================================================
export LIMIT=0  # Full dataset, no limit

# ============================================================
# Configuration
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../../common_config.sh"

MODEL_PATH="models/qwen3-30b"
MODEL_TAG="qwen3-30b"
METHOD_TAG="origin"
DATASET="synsql"

# Parallel settings for 30b
TP_SIZE=${TP_SIZE:-2}             # 30b needs 2 GPUs per process
NUM_GPUS=${NUM_GPUS:-8}           # GPUs per machine
SHARDS_PER_MACHINE=$((NUM_GPUS / TP_SIZE))  # 8/2 = 4 shards per machine
NUM_MACHINES=${NUM_MACHINES:-2}   # Total machines
MACHINE_ID=0                      # This is machine 1
NUM_SHARDS=$((SHARDS_PER_MACHINE * NUM_MACHINES))  # Total shards = 8

# Calculate shard range for this machine
START_SHARD=$((MACHINE_ID * SHARDS_PER_MACHINE))
END_SHARD=$((START_SHARD + SHARDS_PER_MACHINE - 1))

# Output directories
BASE_DIR="eval_tmp/inference/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}"
LOG_DIR="logs/critic-data/${MODEL_TAG}/${DATASET}"

echo "========================================================================"
echo "Parallel Critic Data Generation (30b) - Machine 1"
echo "========================================================================"
echo "Model: ${MODEL_TAG}"
echo "Dataset: ${DATASET} (FULL)"
echo "Machine ID: ${MACHINE_ID} / ${NUM_MACHINES}"
echo "GPUs: ${NUM_GPUS}, TP Size: ${TP_SIZE}"
echo "Shards per machine: ${SHARDS_PER_MACHINE}"
echo "Shards: ${START_SHARD}-${END_SHARD} (total ${NUM_SHARDS})"
echo "Output: ${BASE_DIR}"
echo "Logs: ${LOG_DIR}"
echo "========================================================================"

mkdir -p "$BASE_DIR" "$LOG_DIR"

# ============================================================
# Launch parallel processes
# ============================================================
PIDS=()

for LOCAL_SHARD in $(seq 0 $((SHARDS_PER_MACHINE - 1))); do
    SHARD_ID=$((START_SHARD + LOCAL_SHARD))
    GPU_START=$((LOCAL_SHARD * TP_SIZE))
    GPU_END=$((GPU_START + TP_SIZE - 1))
    GPU_LIST=$(seq -s, $GPU_START $GPU_END)

    OUTPUT_DIR="${BASE_DIR}/shard_${SHARD_ID}"
    LOG_FILE="${LOG_DIR}/shard_${SHARD_ID}.log"

    echo "Launching shard ${SHARD_ID} on GPUs ${GPU_LIST}..."

    CUDA_VISIBLE_DEVICES=${GPU_LIST} python src/self-evolve/run_sql_self_evolve.py \
        --model "$MODEL_PATH" --dataset "$DATASET" --split train \
        --output "${OUTPUT_DIR}" \
        --shard-id ${SHARD_ID} --num-shards ${NUM_SHARDS} \
        --K 16 --final-K 16 --M 4 --T 4 --context-window 1 \
        --temperature 0.8 --max-tokens 2048 --tp-size ${TP_SIZE} --dtype bfloat16 --seed 42 \
        --debug \
        $METHOD_ARGS \
        > "${LOG_FILE}" 2>&1 &

    PIDS+=($!)
    echo "  PID: ${PIDS[-1]}, Log: ${LOG_FILE}"
done

echo ""
echo "========================================================================"
echo "All ${SHARDS_PER_MACHINE} shards launched. Waiting for completion..."
echo "Monitor logs: tail -f ${LOG_DIR}/shard_*.log"
echo "========================================================================"

# Wait for all processes
FAILED=0
for i in "${!PIDS[@]}"; do
    PID=${PIDS[$i]}
    SHARD_ID=$((START_SHARD + i))
    if wait $PID; then
        echo "✓ Shard ${SHARD_ID} completed"
    else
        echo "✗ Shard ${SHARD_ID} failed (PID: ${PID})"
        FAILED=$((FAILED + 1))
    fi
done

echo ""
if [ $FAILED -eq 0 ]; then
    echo "✓ All shards completed successfully!"
else
    echo "✗ ${FAILED} shards failed"
    exit 1
fi
