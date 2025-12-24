#!/bin/bash
# Single-Turn: qwen7b (grpo) on bird
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn qwen7b bird grpo
