#!/bin/bash
# Single-Turn: qwen3-4b (drgrpo) on spider-dev
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn qwen3-4b spider-dev drgrpo
