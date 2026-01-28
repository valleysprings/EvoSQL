#!/bin/bash
# Spider Origin: Iteration-based evolution
# Usage: LIMIT=200 bash run_iteration.sh

set -e
export VERSION=iteration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/run.sh"
