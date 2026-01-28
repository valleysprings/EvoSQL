#!/bin/bash
# Single-Turn: omni7b (origin) on bird
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn omni7b bird origin
