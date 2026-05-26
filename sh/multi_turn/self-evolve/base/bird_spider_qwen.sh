#!/bin/bash
# TAG: self-evolve variants sweep (no_exec / exec / exec_cluster)
# Bird + Spider 4-model sweep: Qwen2.5 Coder 3B/7B, SQL-R1 7B, Qwen3 4B
# Usage:
#   bash bird_spider_qwen.sh
#   DATASET=bird bash bird_spider_qwen.sh
#   DATASET=spider-dev bash bird_spider_qwen.sh
#   DATASET=spider-test bash bird_spider_qwen.sh
#   GPU_GROUPS='4;5;6;7' bash bird_spider_qwen.sh
#   TP_SIZE=2 NUM_GPUS=8 bash bird_spider_qwen.sh
#   TP_SIZE=2 NUM_GPUS=4 bash bird_spider_qwen.sh  # runs two models at a time
#   SELF_EVOLVE_SINGLE_VARIANT=specific PROMPT_STYLE=exec USE_CLUSTER_MODE_SELF=true LOG_SUFFIX=cluster bash bird_spider_qwen.sh
#   SELF_EVOLVE_VARIANTS='no_exec exec exec_cluster' bash bird_spider_qwen.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

# all: run no_exec / exec / exec_cluster.
# specific: run exactly the variant configured by PROMPT_STYLE / USE_CLUSTER_MODE_SELF / LOG_SUFFIX.
SELF_EVOLVE_SINGLE_VARIANT="${SELF_EVOLVE_SINGLE_VARIANT:-all}"
case "$SELF_EVOLVE_SINGLE_VARIANT" in
    0|false|False|FALSE|no|No|NO|off|Off|OFF)
        SELF_EVOLVE_SINGLE_VARIANT="all"
        ;;
    1|true|True|TRUE|yes|Yes|YES|on|On|ON)
        SELF_EVOLVE_SINGLE_VARIANT="specific"
        ;;
esac
if [ "$SELF_EVOLVE_SINGLE_VARIANT" != "all" ] && [ "$SELF_EVOLVE_SINGLE_VARIANT" != "specific" ]; then
    echo "SELF_EVOLVE_SINGLE_VARIANT must be all or specific, got: ${SELF_EVOLVE_SINGLE_VARIANT}" >&2
    exit 1
fi

if [ "$SELF_EVOLVE_SINGLE_VARIANT" = "all" ]; then
    DEFAULT_SELF_EVOLVE_VARIANTS=(
        "no_exec"
        "exec"
        "exec_cluster"
    )

    if [ -n "${SELF_EVOLVE_VARIANTS:-}" ]; then
        # shellcheck disable=SC2206
        VARIANTS=(${SELF_EVOLVE_VARIANTS})
    else
        VARIANTS=("${DEFAULT_SELF_EVOLVE_VARIANTS[@]}")
    fi

    export VERSION="${1:-${VERSION:-self-evolve}}"
    export TTS2_AUTO_RLAUNCH="${TTS2_AUTO_RLAUNCH:-0}"
    export LOCAL_DEBUG="${LOCAL_DEBUG:-0}"

    echo "========================================================================"
    echo "Running self-evolve variants with ${BASH_SOURCE[0]}"
    echo "Variants: ${VARIANTS[*]}"
    echo "VERSION=${VERSION} LIMIT=${LIMIT:-200} DATASET=${DATASET:-bird} GPU_GROUPS=${GPU_GROUPS:-0;1;2;3}"
    echo "========================================================================"

    for variant in "${VARIANTS[@]}"; do
        case "$variant" in
            no_exec|no-exec)
                prompt_style="no_exec"
                use_cluster="false"
                log_suffix=""
                display_name="no_exec"
                ;;
            exec)
                prompt_style="exec"
                use_cluster="false"
                log_suffix=""
                display_name="exec"
                ;;
            exec_cluster|exec-cluster|exec+cluster)
                prompt_style="exec"
                use_cluster="true"
                log_suffix=""
                display_name="exec + cluster"
                ;;
            *)
                echo "Unknown SELF_EVOLVE_VARIANTS entry: $variant" >&2
                echo "Valid entries: no_exec, exec, exec_cluster" >&2
                exit 1
                ;;
        esac

        echo ""
        echo "========================================================================"
        echo "Starting self-evolve variant: ${display_name}"
        echo "PROMPT_STYLE=${prompt_style}, USE_CLUSTER_MODE_SELF=${use_cluster}, LOG_SUFFIX=${log_suffix:-<none>}"
        echo "========================================================================"

        SELF_EVOLVE_SINGLE_VARIANT=specific \
        PROMPT_STYLE="$prompt_style" \
        USE_CLUSTER_MODE_SELF="$use_cluster" \
        LOG_SUFFIX="$log_suffix" \
        bash "$SCRIPT_DIR/bird_spider_qwen.sh" "$VERSION"

        echo "Completed self-evolve variant: ${display_name}"
    done

    echo ""
    echo "All self-evolve variants completed."
    exit 0
fi

VERSION=${1:-${VERSION:-self-evolve}}
LIMIT=${LIMIT:-0}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
DATASET=${DATASET:-}
TP_SIZE=${TP_SIZE:-1}
NUM_GPUS=${NUM_GPUS:-${RLAUNCH_GPU:-4}}
# GPU_GROUPS="${GPU_GROUPS:-0;1;2;3}"
GPU_GROUPS="${GPU_GROUPS:-4;5;6;7}"
export TTS2_AUTO_RLAUNCH=${TTS2_AUTO_RLAUNCH:-0}
export LOCAL_DEBUG=${LOCAL_DEBUG:-0}

export RLAUNCH_GPU="${RLAUNCH_GPU:-${NUM_GPUS}}"
export GPU_LAUNCHER="${GPU_LAUNCHER:-${PROJECT_ROOT}/sh/4gpu_luancher.sh}"
source "${SCRIPT_DIR}/../../common_config.sh"

LOG_VERSION="${RUN_LABEL}"
LOG_TAG="${LOG_SUFFIX:-${CRITIC_LOG_SUFFIX:-}}"
if [ -n "$LOG_TAG" ]; then
    export LOG_SUFFIX="$LOG_TAG"
fi
export TP_SIZE

if [ -n "$DATASET" ]; then
    DATASETS=("$DATASET")
else
    DATASETS=("bird" "spider-dev" "spider-test")
    # DATASETS=("spider-dev" "spider-test")
    # DATASETS=("bird" "spider-dev")
    # DATASETS=("bird")
fi

if [ "$TP_SIZE" != "1" ] && [ "$TP_SIZE" != "2" ]; then
    echo "TP_SIZE must be 1 or 2, got: ${TP_SIZE}" >&2
    exit 1
fi

if [ -z "${GPU_GROUPS:-}" ]; then
    case "$NUM_GPUS" in
        4|8) ;;
        *)
            echo "NUM_GPUS must be 4 or 8 when GPU_GROUPS is not set, got: ${NUM_GPUS}" >&2
            exit 1
            ;;
    esac
    GPU_GROUPS=""
    for ((gpu=0; gpu<NUM_GPUS; gpu+=TP_SIZE)); do
        if [ "$TP_SIZE" = "1" ]; then
            group="$gpu"
        else
            group="${gpu},$((gpu + 1))"
        fi
        if [ -z "$GPU_GROUPS" ]; then
            GPU_GROUPS="$group"
        else
            GPU_GROUPS="${GPU_GROUPS};${group}"
        fi
    done
fi
IFS=';' read -ra GPU_GROUP_ARRAY <<< "$GPU_GROUPS"
if [ "${#GPU_GROUP_ARRAY[@]}" -eq 0 ]; then
    echo "GPU_GROUPS must contain at least one group, e.g. GPU_GROUPS='0,1;2,3'" >&2
    exit 1
fi

echo "========================================================================"
echo "Bird + Spider 4-model sweep: Running 4 models (TP=${TP_SIZE}, GPU_GROUPS=${GPU_GROUPS}, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "Datasets: ${DATASETS[*]}"
echo "Version: ${VERSION} | Limit: ${LIMIT} | Resume: ${RESUME} | Eval Only: ${EVAL_ONLY} | Debug: ${DEBUG} | Delay: ${DELAY}s"
echo "========================================================================"

trap '' HUP

choose_free_port() {
    python - <<'PY'
import socket

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
}

run_on_gpu_group() {
    local gpu_group=$1
    local script=$2
    local log=$3
    local model_path=$4
    local model_name=$5
    local enable_thinking=$6
    local dataset=$7
    local master_port
    master_port=$(choose_free_port)
    if [ "$DELAY" -gt 0 ] 2>/dev/null; then
        (
            sleep "$DELAY" && \
            CUDA_VISIBLE_DEVICES=$gpu_group \
            MASTER_ADDR=127.0.0.1 \
            MASTER_PORT=$master_port \
            TP_SIZE=$TP_SIZE \
            CHUNK_SIZE=$CHUNK_SIZE \
            VERSION=$VERSION \
            LIMIT=$LIMIT \
            RESUME=$RESUME \
            EVAL_ONLY=$EVAL_ONLY \
            TTS2_AUTO_RLAUNCH=$TTS2_AUTO_RLAUNCH \
            LOCAL_DEBUG=$LOCAL_DEBUG \
            DEBUG=$DEBUG \
            PROMPT_STYLE=$PROMPT_STYLE \
            USE_CLUSTER_MODE_SELF=$USE_CLUSTER_MODE_SELF \
            LOG_SUFFIX=$LOG_SUFFIX \
            ENABLE_THINKING="$enable_thinking" \
            bash "$script" "$model_path" "$model_name"
        ) > "$log" 2>&1 &
        echo "  GPUs $gpu_group: $model_name on $dataset (PID: $!, MASTER_PORT: $master_port) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu_group \
        MASTER_ADDR=127.0.0.1 \
        MASTER_PORT=$master_port \
        TP_SIZE=$TP_SIZE \
        CHUNK_SIZE=$CHUNK_SIZE \
        VERSION=$VERSION \
        LIMIT=$LIMIT \
        RESUME=$RESUME \
        EVAL_ONLY=$EVAL_ONLY \
        TTS2_AUTO_RLAUNCH=$TTS2_AUTO_RLAUNCH \
        LOCAL_DEBUG=$LOCAL_DEBUG \
        DEBUG=$DEBUG \
        PROMPT_STYLE=$PROMPT_STYLE \
        USE_CLUSTER_MODE_SELF=$USE_CLUSTER_MODE_SELF \
        LOG_SUFFIX=$LOG_SUFFIX \
        ENABLE_THINKING="$enable_thinking" \
        bash "$script" "$model_path" "$model_name" > "$log" 2>&1 &
        echo "  GPUs $gpu_group: $model_name on $dataset (PID: $!, MASTER_PORT: $master_port)"
    fi
}

CASES=(
    "qwen2.5-coder-3b|models/qwen2.5-coder-3b|"
    "qwen2.5-coder-7b|models/qwen2.5-coder-7b|"
    "sql-r1-7b|models/sql-r1-7b|"
    "qwen3-4b|models/qwen3-4b|false"
)

for dataset in "${DATASETS[@]}"; do
    if [ "$dataset" = "bird" ]; then
        target_script="${SCRIPT_DIR}/../../standard/bird.sh"
    else
        target_script="${SCRIPT_DIR}/../../standard/${dataset}.sh"
    fi

    echo ""
    echo "Starting ${dataset} 4-model experiments (${#GPU_GROUP_ARRAY[@]} GPU groups)..."

    running=0
    for i in "${!CASES[@]}"; do
        IFS='|' read -r name model_path enable_thinking <<< "${CASES[$i]}"
        log_dir="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${M_LOG_TAG}/${dataset}/${name}"
        if [ -n "$LOG_TAG" ]; then
            log_dir="${log_dir}/${LOG_TAG}"
        fi
        mkdir -p "$log_dir"
        group_index=$((i % ${#GPU_GROUP_ARRAY[@]}))
        run_on_gpu_group "${GPU_GROUP_ARRAY[$group_index]}" "${target_script}" "${log_dir}/shell.log" "$model_path" "$name" "$enable_thinking" "$dataset"
        running=$((running + 1))
        if [ "$running" -eq "${#GPU_GROUP_ARRAY[@]}" ]; then
            wait
            running=0
        fi
    done

    echo ""
    monitor_dir="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${M_LOG_TAG}/${dataset}/{qwen2.5-coder-3b,qwen2.5-coder-7b,sql-r1-7b,qwen3-4b}"
    if [ -n "$LOG_TAG" ]; then
        monitor_dir="${monitor_dir}/${LOG_TAG}"
    fi
    echo "Monitor: tail -f ${monitor_dir}/shell.log"
    echo "Waiting for ${dataset} experiments to complete..."
    wait
    echo "${dataset} 4-model sweep completed!"
done

echo ""
echo "All dataset sweeps completed!"
