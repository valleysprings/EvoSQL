#!/bin/bash
# Critic Data Generation Pipeline: qwen3-30b
# Two-phase pipeline:
#   Phase 1: Parallel self-evolve (8 GPUs, TP=4, 2 shards per machine)
#   Phase 2: Extract & build critic training data
#
# Usage:
#   # Full dataset (4 machines, run on each)
#   MACHINE_ID=0 bash sh/multi_turn/critic-data/gen/qwen3-30b.sh
#   MACHINE_ID=1 bash sh/multi_turn/critic-data/gen/qwen3-30b.sh
#   ...
#
#   # Single machine (2 shards, TP=4)
#   NUM_MACHINES=1 bash sh/multi_turn/critic-data/gen/qwen3-30b.sh
#
#   # Skip phase 1 (only run data generation)
#   SKIP_PHASE1=1 bash sh/multi_turn/critic-data/gen/qwen3-30b.sh
set -e

# ============================================================
# Force FULL dataset
# ============================================================
export LIMIT=0

# ============================================================
# Configuration
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../common_config.sh"

MODEL_PATH="models/qwen3-30b"
MODEL_TAG="qwen3-30b"
METHOD_TAG="origin"
DATASET="synsql"

# Parallel settings for 30b (needs TP=4)
TP_SIZE=4
NUM_GPUS=${NUM_GPUS:-8}
SHARDS_PER_MACHINE=$((NUM_GPUS / TP_SIZE))  # 8/4 = 2 shards per machine
NUM_MACHINES=${NUM_MACHINES:-1}
MACHINE_ID=${MACHINE_ID:-0}
NUM_SHARDS=$((SHARDS_PER_MACHINE * NUM_MACHINES))  # 2*4 = 8 total

# Calculate shard range for this machine
START_SHARD=$((MACHINE_ID * SHARDS_PER_MACHINE))
END_SHARD=$((START_SHARD + SHARDS_PER_MACHINE - 1))

# Output directories
BASE_DIR="eval_tmp/inference/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}"
LOG_DIR="logs/critic-data/${MODEL_TAG}/${DATASET}"
DATA_OUTPUT_DIR="data/critic-data/${LIMIT_PREFIX}${VERSION}/${DATASET}/${METHOD_TAG}/${MODEL_TAG}"

echo "========================================================================"
echo "Critic Data Generation Pipeline - ${MODEL_TAG}"
echo "========================================================================"
echo "Model: ${MODEL_TAG}"
echo "Dataset: ${DATASET} (FULL)"
echo "Machine ID: ${MACHINE_ID} / ${NUM_MACHINES}"
echo "GPUs: ${NUM_GPUS}, TP Size: ${TP_SIZE}"
echo "Shards per machine: ${SHARDS_PER_MACHINE}"
echo "Shards: ${START_SHARD}-${END_SHARD} (total ${NUM_SHARDS})"
echo "Output: ${BASE_DIR}"
echo "Data Output: ${DATA_OUTPUT_DIR}"
echo "Logs: ${LOG_DIR}"
echo "========================================================================"

mkdir -p "$BASE_DIR" "$LOG_DIR" "$DATA_OUTPUT_DIR"

# ============================================================
# PHASE 1: Parallel Self-Evolve
# ============================================================
if [ "${SKIP_PHASE1:-0}" != "1" ]; then
    echo ""
    echo "========================================================================"
    echo "PHASE 1: Running parallel self-evolve (shards ${START_SHARD}-${END_SHARD})"
    echo "========================================================================"

    PIDS=()

    for LOCAL_SHARD in $(seq 0 $((SHARDS_PER_MACHINE - 1))); do
        SHARD_ID=$((START_SHARD + LOCAL_SHARD))
        # Each shard uses TP_SIZE GPUs
        GPU_START=$((LOCAL_SHARD * TP_SIZE))
        GPU_END=$((GPU_START + TP_SIZE - 1))
        GPU_IDS=$(seq -s, $GPU_START $GPU_END)

        OUTPUT_DIR="${BASE_DIR}/shard_${SHARD_ID}"
        LOG_FILE="${LOG_DIR}/shard_${SHARD_ID}.log"

        echo "Launching shard ${SHARD_ID} on GPUs ${GPU_IDS}..."

        CUDA_VISIBLE_DEVICES=${GPU_IDS} python src/self_evolve/run_sql_self_evolve.py \
            --model "$MODEL_PATH" --dataset "$DATASET" --split full \
            --output "${OUTPUT_DIR}" \
            --shard-id ${SHARD_ID} --num-shards ${NUM_SHARDS} \
            --K 16 --final-K 16 --M 4 --T 4 --context-window 1 \
            --temperature 0.8 --max-tokens 2048 --tp-size ${TP_SIZE} --dtype bfloat16 --seed 42 \
            \
            $METHOD_ARGS \
            > "${LOG_FILE}" 2>&1 &

        PIDS+=($!)
        echo "  PID: ${PIDS[-1]}, Log: ${LOG_FILE}"
    done

    echo ""
    echo "All ${SHARDS_PER_MACHINE} shards launched. Waiting for completion..."
    echo "Monitor: tail -f ${LOG_DIR}/shard_*.log"
    echo ""

    # Wait for all processes
    FAILED=0
    for i in "${!PIDS[@]}"; do
        PID=${PIDS[$i]}
        SHARD_ID=$((START_SHARD + i))
        if wait $PID; then
            echo "  Shard ${SHARD_ID} completed"
        else
            echo "  Shard ${SHARD_ID} failed (PID: ${PID})"
            FAILED=$((FAILED + 1))
        fi
    done

    if [ $FAILED -gt 0 ]; then
        echo "ERROR: ${FAILED} shards failed in Phase 1"
        exit 1
    fi
    echo "Phase 1 completed successfully!"
else
    echo ""
    echo "PHASE 1: Skipped (SKIP_PHASE1=1)"
fi

# ============================================================
# PHASE 2: Extract & Build Critic Data
# Only run on machine 0 (or when single machine)
# ============================================================
if [ "${MACHINE_ID}" -eq 0 ] && [ "${SKIP_PHASE2:-0}" != "1" ]; then
    echo ""
    echo "========================================================================"
    echo "PHASE 2: Extracting candidates and building critic data"
    echo "========================================================================"

    ALL_CANDIDATES="${DATA_OUTPUT_DIR}/all_candidates.jsonl"
    CRITIC_TRAINING="${DATA_OUTPUT_DIR}/critic_training.jsonl"

    # Wait for other machines if multi-machine setup
    if [ "${NUM_MACHINES}" -gt 1 ]; then
        echo "Multi-machine setup detected. Waiting for all shards..."
        echo "Make sure all machines have completed Phase 1 before continuing."
        echo ""
        read -p "Press Enter when all machines are done, or Ctrl+C to abort..."
    fi

    # Step 2.1: Extract candidates
    echo ""
    echo "Step 2.1: Extracting candidates from checkpoints..."
    python src/utils/parser/for_critic.py \
        --checkpoint-dir "$BASE_DIR" \
        --output "$ALL_CANDIDATES" \
        --num-shards "$NUM_SHARDS" \
        --workers 8

    echo "  Output: $ALL_CANDIDATES"
    echo "  Count: $(wc -l < "$ALL_CANDIDATES") entries"

    # Step 2.2: Build critic training data
    echo ""
    echo "Step 2.2: Building critic training data..."
    python src/sql_repair/detector/data_gen/filter_critic_data.py \
        --input "$ALL_CANDIDATES" \
        --output "$CRITIC_TRAINING" \
        --only-high-conf-wrong \
        --deduplicate \
        --no-analyze

    echo "  Output: $CRITIC_TRAINING"
    echo "  Count: $(wc -l < "$CRITIC_TRAINING") entries"

    echo ""
    echo "========================================================================"
    echo "Pipeline Complete!"
    echo "========================================================================"
    echo "Generated files:"
    echo "  All candidates:  $ALL_CANDIDATES"
    echo "  Critic training: $CRITIC_TRAINING"
    echo ""
    echo "Next step - STaR training:"
    echo "  bash sh/multi_turn/critic-train/star/qwen3-30b.sh"
    echo "========================================================================"
elif [ "${MACHINE_ID}" -ne 0 ]; then
    echo ""
    echo "PHASE 2: Skipped (running on machine ${MACHINE_ID}, phase 2 runs on machine 0)"
else
    echo ""
    echo "PHASE 2: Skipped (SKIP_PHASE2=1)"
fi
