#!/bin/bash
# Hybrid: 4b Generator + 30b Critic
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../../common_config.sh"

GENERATOR_MODEL="models/qwen3-4b"
CRITIC_MODEL="models/qwen3-30b"
MODEL_TAG="4b-gen-30b-critic"
DATASET="bird"

BASE_DIR="eval_tmp/inference/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG}/origin/${DATASET}"
LIMIT_ARG=$(get_limit_arg)

echo "Hybrid: ${GENERATOR_MODEL} + ${CRITIC_MODEL} | ${VERSION} | Limit: ${LIMIT:-0}"
mkdir -p "$BASE_DIR"

python src/run.py \
    --model "$GENERATOR_MODEL" \
    --critic-model "$CRITIC_MODEL" \
    --dataset "$DATASET" --split dev \
    --output "${BASE_DIR}" $LIMIT_ARG \
    --K 16 --M-list "1,2,4" --T 4 \
    --temperature 0.8 --max-tokens 2048 --tp-size 1 --dtype bfloat16 --seed 42 \
    $METHOD_ARGS
