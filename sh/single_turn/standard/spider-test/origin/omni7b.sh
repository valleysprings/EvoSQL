#!/bin/bash
# Single-Turn: omni7b (origin) on spider-test
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn omni7b spider-test origin
