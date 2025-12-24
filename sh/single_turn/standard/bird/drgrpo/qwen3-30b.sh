#!/bin/bash
# Single-Turn: qwen3-30b (drgrpo) on bird
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn qwen3-30b bird drgrpo
