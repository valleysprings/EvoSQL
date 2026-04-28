#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERSION="${VERSION:-self-evolve}"
RUN_FAMILY="${RUN_FAMILY:-Self-evolve}"
LIMIT=${LIMIT:-200}
K=${K:-16}
DEBUG=${DEBUG:-1}
DELAY=${DELAY:-0}
TP_SIZE=${TP_SIZE:-2}
CHUNK_SIZE=${CHUNK_SIZE:-200}
export VERSION RUN_FAMILY LIMIT K DEBUG DELAY TP_SIZE CHUNK_SIZE

source "${SCRIPT_DIR}/../../../common_config.sh"

TTS2_AUTO_RLAUNCH=0 VERSION="$VERSION" RUN_FAMILY="$RUN_FAMILY" \
  exec bash "${SCRIPT_DIR}/../../../co-evolve/training/standard/bird_spider_full.sh" "$@"
