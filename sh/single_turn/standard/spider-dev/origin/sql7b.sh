#!/bin/bash
# Single-Turn: sql7b (origin) on spider-dev
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn sql7b spider-dev origin
