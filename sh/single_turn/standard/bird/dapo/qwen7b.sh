#!/bin/bash
# Single-Turn: qwen7b (dapo) on bird
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn qwen7b bird dapo
