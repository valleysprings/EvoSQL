#!/bin/bash
# Bird Origin Machine 2: 后 4 个 origin 模型, Tp=2, chunk=200
# Usage: bash bird_other.sh [self-evolve|co-evolve|adaptive]

set -e

VERSION=${1:-${VERSION:-self-evolve}}
LIMIT=${LIMIT:-0}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common_config.sh"

LOG_VERSION="${RUN_LABEL}"
export TP_SIZE=2
export LOG_SUFFIX=machine2
BIRD_SCRIPT="${SCRIPT_DIR}/../standard/bird.sh"
LOG_DIR="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/bird/"

echo "========================================================================"
echo "Bird Origin Machine 2: 4 models, Tp=2, chunk=${CHUNK_SIZE}"
echo "========================================================================"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Debug: ${DEBUG}"
echo "========================================================================"

trap '' HUP

run_on_gpu() {
    local gpus=$1; local script=$2; local log=$3
    shift 3
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        ( sleep $DELAY && CUDA_VISIBLE_DEVICES=$gpus TP_SIZE=2 CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE bash "$script" "$@" ) > "$log" 2>&1 &
        echo "  GPU $gpus: $(basename $script) $1 (PID: $!) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpus TP_SIZE=2 CHUNK_SIZE=$CHUNK_SIZE VERSION=$VERSION LIMIT=$LIMIT RESUME=$RESUME DEBUG=$DEBUG PROMPT_STYLE=$PROMPT_STYLE bash "$script" "$@" > "$log" 2>&1 &
        echo "  GPU $gpus: $1 (PID: $!)"
    fi
}


MODELS=(
    "models/sql-r1-3b|sql-r1-3b"
    "models/sql-r1-7b|sql-r1-7b"
    "models/omnisql-7b|omnisql7b"
    "models/gpt-oss-20b|gptoss20b"
)

GPU_PAIRS=("0,1" "2,3" "4,5" "6,7")

for i in "${!MODELS[@]}"; do
    IFS='|' read -r model_path model_tag <<< "${MODELS[$i]}"
    run_on_gpu "${GPU_PAIRS[$i]}" "${BIRD_SCRIPT}" "${LOG_DIR}/${model_tag}.log" "$model_path" "$model_tag"
done

echo ""
echo "Monitor: tail -f ${LOG_DIR}/*.log"
echo "Waiting for all experiments to complete..."
wait
echo "Bird Origin Machine 2 completed!"
