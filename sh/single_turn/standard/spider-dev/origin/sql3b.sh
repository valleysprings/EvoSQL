#!/bin/bash
# Single-Turn: sql3b (origin) on spider-dev
set -e
cd "$(dirname "$0")/../../../../.."
source sh/single_turn/common_config.sh
run_single_turn sql3b spider-dev origin
