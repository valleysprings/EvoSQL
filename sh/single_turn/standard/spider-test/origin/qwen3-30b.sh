#!/bin/bash
# Single-Turn: qwen3-30b (origin) on spider-test
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn qwen3-30b spider-test origin
