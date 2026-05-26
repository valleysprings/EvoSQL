#!/bin/bash
# Bird + Spider 4-GPU sweep: Qwen2.5 Coder 3B/7B, SQL-R1 7B, Qwen3 4B
# Usage:
#   bash bird_spider_qwen.sh
#   DATASET=bird bash bird_spider_qwen.sh
#   DATASET=spider-dev bash bird_spider_qwen.sh
#   DATASET=spider-test bash bird_spider_qwen.sh
#   GPU_GROUPS='0;1;2;3' bash bird_spider_qwen.sh
#   DATASET=bird RESUME_FROM_ELICIT=1 EVAL_ONLY=1 bash bird_spider_qwen.sh

set -e

VERSION=${1:-${VERSION:-co-evolve}}
LIMIT=${LIMIT:-0}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
RESUME_FROM_ELICIT=${RESUME_FROM_ELICIT:-${RESUME:-0}}
DATASET=${DATASET:-}
TP_SIZE=1
# GPU_GROUPS="${GPU_GROUPS:-0;1;2;3}"
GPU_GROUPS="${GPU_GROUPS:-4;5;6;7}"
export TTS2_AUTO_RLAUNCH=${TTS2_AUTO_RLAUNCH:-0}
export LOCAL_DEBUG=${LOCAL_DEBUG:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
export GPU_LAUNCHER="${GPU_LAUNCHER:-${PROJECT_ROOT}/sh/4gpu_luancher.sh}"
source "${SCRIPT_DIR}/../../common_config.sh"

export TP_SIZE

LOG_VERSION="${RUN_LABEL}"
LOG_TAG="${LOG_SUFFIX:-}"
case "${CO_EVOLVE_CRITIC_IN_RUN_LABEL:-0}" in
    1|true|True|TRUE|yes|Yes|YES|on|On|ON)
        ;;
    *)
        LOG_TAG="${LOG_TAG:-${CRITIC_LOG_SUFFIX:-${CRITIC_MODE:-group}}}"
        ;;
esac
if [ -n "$LOG_TAG" ]; then
    export LOG_SUFFIX="$LOG_TAG"
else
    export LOG_SUFFIX=""
fi

if [ -n "$DATASET" ]; then
    DATASETS=("$DATASET")
else
    # DATASETS=("bird" "spider-dev" "spider-test")
    DATASETS=("spider-dev" "spider-test")
    # DATASETS=("spider-dev")
    # DATASETS=("bird" "spider-dev")
    # DATASETS=("bird")
fi

echo "========================================================================"
echo "Bird + Spider 4-GPU sweep: Running 4 models on GPU_GROUPS=${GPU_GROUPS} (Tp=1, chunk=${CHUNK_SIZE})"
echo "========================================================================"
echo "Datasets: ${DATASETS[*]}"
echo "Version: ${VERSION} | Limit: ${LIMIT} | ResumeFromElicit: ${RESUME_FROM_ELICIT} | Eval Only: ${EVAL_ONLY} | BestOfK Rerank: ${BEST_OF_K_RERANK} | Debug: ${DEBUG} | Delay: ${DELAY}s"
echo "========================================================================"

IFS=';' read -ra GPU_GROUP_ARRAY <<< "$GPU_GROUPS"
if [ "${#GPU_GROUP_ARRAY[@]}" -eq 0 ]; then
    echo "GPU_GROUPS must contain at least one group, e.g. GPU_GROUPS='1;2;3;4'" >&2
    exit 1
fi

trap '' HUP

choose_free_port() {
    python - <<'PY'
import socket

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
}

run_on_gpu() {
    local gpu=$1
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
            CUDA_VISIBLE_DEVICES=$gpu \
            MASTER_ADDR=127.0.0.1 \
            MASTER_PORT=$master_port \
            TP_SIZE=1 \
            CHUNK_SIZE=$CHUNK_SIZE \
            VERSION=$VERSION \
            LIMIT=$LIMIT \
            RESUME_FROM_ELICIT=$RESUME_FROM_ELICIT \
            EVAL_ONLY=$EVAL_ONLY \
            TTS2_AUTO_RLAUNCH=$TTS2_AUTO_RLAUNCH \
            LOCAL_DEBUG=$LOCAL_DEBUG \
            DEBUG=$DEBUG \
            PROMPT_STYLE=$PROMPT_STYLE \
            CRITIC_MODE=$CRITIC_MODE \
            CRITIC_PROMPT=$CRITIC_PROMPT \
            LOG_SUFFIX=$LOG_SUFFIX \
            WANDB_INFERENCE_LOG=$WANDB_INFERENCE_LOG \
            WANDB_MODE=$WANDB_MODE \
            WANDB_DISABLED=$WANDB_DISABLED \
            ENABLE_THINKING="$enable_thinking" \
            bash "$script" "$model_path" "$model_name"
        ) > "$log" 2>&1 &
        local pid=$!
        RUN_PIDS+=("$pid")
        RUN_DESCS+=("$model_name on $dataset GPU $gpu")
        echo "  GPU $gpu: $model_name on $dataset (PID: $pid, MASTER_PORT: $master_port) [delayed ${DELAY}s]"
    else
        CUDA_VISIBLE_DEVICES=$gpu \
        MASTER_ADDR=127.0.0.1 \
        MASTER_PORT=$master_port \
        TP_SIZE=1 \
        CHUNK_SIZE=$CHUNK_SIZE \
        VERSION=$VERSION \
        LIMIT=$LIMIT \
        RESUME_FROM_ELICIT=$RESUME_FROM_ELICIT \
        EVAL_ONLY=$EVAL_ONLY \
        TTS2_AUTO_RLAUNCH=$TTS2_AUTO_RLAUNCH \
        LOCAL_DEBUG=$LOCAL_DEBUG \
        DEBUG=$DEBUG \
        PROMPT_STYLE=$PROMPT_STYLE \
        CRITIC_MODE=$CRITIC_MODE \
        CRITIC_PROMPT=$CRITIC_PROMPT \
        LOG_SUFFIX=$LOG_SUFFIX \
        WANDB_INFERENCE_LOG=$WANDB_INFERENCE_LOG \
        WANDB_MODE=$WANDB_MODE \
        WANDB_DISABLED=$WANDB_DISABLED \
        ENABLE_THINKING="$enable_thinking" \
        bash "$script" "$model_path" "$model_name" > "$log" 2>&1 &
        local pid=$!
        RUN_PIDS+=("$pid")
        RUN_DESCS+=("$model_name on $dataset GPU $gpu")
        echo "  GPU $gpu: $model_name on $dataset (PID: $pid, MASTER_PORT: $master_port)"
    fi
}

run_debug_diagnostics() {
    local dataset=$1

    if [ "$DEBUG" != "1" ]; then
        return 0
    fi

    echo ""
    echo "DEBUG diagnostics: greedy miss but pass@K hit (${dataset})"
    for case in "${CASES[@]}"; do
        IFS='|' read -r name _model_path _enable_thinking <<< "$case"
        local critic_log_suffix="${LOG_TAG:-}"
        local log_base="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${M_LOG_TAG}/${dataset}/${name}"
        if [ -n "$critic_log_suffix" ]; then
            log_base="${log_base}/${critic_log_suffix}"
        fi
        local candidate_file="${log_base}/candidate/${name}_${M_LOG_TAG}_candidates.jsonl"

        for round in $(seq 1 "${EXP_T}"); do
            local pred_base="eval_tmp/${LIMIT_PREFIX}${LOG_VERSION}/${name}/origin/${dataset}"
            local pred_file
            if [ -n "$critic_log_suffix" ]; then
                pred_file="${pred_base}/${critic_log_suffix}/${M_LOG_TAG}/${dataset}_T${round}_results.json"
            else
                pred_file="${pred_base}/${M_LOG_TAG}/${dataset}_T${round}_results.json"
            fi
            local fallback_m_pred_file="${pred_base}/${M_LOG_TAG}/${dataset}_T${round}_results.json"
            local fallback_critic_pred_file="${pred_base}/${critic_log_suffix}/${M_LOG_TAG}/${dataset}_T${round}_results.json"
            local fallback_pred_file="${pred_base}/${dataset}_T${round}_results.json"
            local output_json="${log_base}/candidate/${name}_${M_LOG_TAG}_T${round}_greedy_miss_pass_hit.json"
            local output_csv="${log_base}/candidate/${name}_${M_LOG_TAG}_T${round}_greedy_miss_pass_hit.csv"

            if [ ! -f "$pred_file" ]; then
                if [ -f "$fallback_pred_file" ]; then
                    pred_file="$fallback_pred_file"
                elif [ -f "$fallback_m_pred_file" ]; then
                    pred_file="$fallback_m_pred_file"
                elif [ -n "$critic_log_suffix" ] && [ -f "$fallback_critic_pred_file" ]; then
                    pred_file="$fallback_critic_pred_file"
                else
                    echo "  skip ${name} T${round}: missing ${pred_file}"
                    continue
                fi
            fi

            echo "  diagnosing ${name} T${round}..."
            local diagnose_cmd=(
                python "${PROJECT_ROOT}/src/utils/eval/diagnose_greedy_miss_pass_hit.py"
                --pred-file "$pred_file" \
                --output-json "$output_json" \
                --output-csv "$output_csv" \
                --k "$K"
            )
            if [ -f "$candidate_file" ]; then
                diagnose_cmd+=(--candidate-file "$candidate_file")
            else
                echo "  candidate metadata missing for ${name}; running diagnosis without ${candidate_file}"
            fi
            if "${diagnose_cmd[@]}"; then
                if [ "$round" = "${EXP_T}" ]; then
                    cp "$output_json" "${log_base}/candidate/${name}_${M_LOG_TAG}_greedy_miss_pass_hit.json"
                    cp "$output_csv" "${log_base}/candidate/${name}_${M_LOG_TAG}_greedy_miss_pass_hit.csv"
                fi
            else
                echo "  warning: diagnosis failed for ${name} T${round}"
            fi
        done
    done
}

if [ -n "${CASES_OVERRIDE:-}" ]; then
    mapfile -t CASES < <(printf '%s\n' "$CASES_OVERRIDE" | sed '/^[[:space:]]*$/d')
else
    CASES=(
        "qwen2.5-coder-3b|models/qwen2.5-coder-3b|"
        "qwen2.5-coder-7b|models/qwen2.5-coder-7b|"
        "sql-r1-7b|models/sql-r1-7b|"
        "qwen3-4b|models/qwen3-4b|false"
    )
fi

for dataset in "${DATASETS[@]}"; do
    if [ "$dataset" = "bird" ]; then
        target_script="${SCRIPT_DIR}/../../standard/bird.sh"
    else
        target_script="${SCRIPT_DIR}/../../standard/${dataset}.sh"
    fi

    echo ""
    echo "Starting ${dataset} 4-GPU experiments (4 models, GPU_GROUPS=${GPU_GROUPS})..."
    RUN_PIDS=()
    RUN_DESCS=()

    for i in "${!CASES[@]}"; do
        IFS='|' read -r name model_path enable_thinking <<< "${CASES[$i]}"
        log_dir="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${M_LOG_TAG}/${dataset}/${name}"
        if [ -n "$LOG_TAG" ]; then
            log_dir="${log_dir}/${LOG_TAG}"
        fi
        mkdir -p "$log_dir"
        group_index=$((i % ${#GPU_GROUP_ARRAY[@]}))
        run_on_gpu "${GPU_GROUP_ARRAY[$group_index]}" "${target_script}" "${log_dir}/shell.log" "$model_path" "$name" "$enable_thinking" "$dataset"
    done

    echo ""
    monitor_dir="logs/multi_turn/${LIMIT_PREFIX}${LOG_VERSION}/${M_LOG_TAG}/${dataset}/{qwen2.5-coder-3b,qwen2.5-coder-7b,sql-r1-7b,qwen3-4b}"
    if [ -n "$LOG_TAG" ]; then
        monitor_dir="${monitor_dir}/${LOG_TAG}"
    fi
    printf '%s\n' "Monitor: tail -f ${monitor_dir}/shell.log"
    echo "Waiting for ${dataset} experiments to complete..."
    run_failed=0
    for i in "${!RUN_PIDS[@]}"; do
        if ! wait "${RUN_PIDS[$i]}"; then
            echo "  failed: ${RUN_DESCS[$i]} (PID: ${RUN_PIDS[$i]})" >&2
            run_failed=1
        fi
    done
    if [ "$run_failed" -ne 0 ]; then
        echo "${dataset} 4-GPU sweep failed!" >&2
        exit 1
    fi
    echo "${dataset} 4-GPU sweep completed!"
    run_debug_diagnostics "$dataset"
done

echo ""
echo "All 4-GPU dataset sweeps completed!"
