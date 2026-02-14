#!/bin/bash
# Bird Origin: Iteration-based evolution (with exec info)
# Usage: LIMIT=200 bash run_iteration.sh

set -e
export VERSION=iteration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../origin.sh"
