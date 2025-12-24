#!/bin/bash
# Single-Turn: gptoss20b (origin) on spider-dev
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn gptoss20b spider-dev origin
