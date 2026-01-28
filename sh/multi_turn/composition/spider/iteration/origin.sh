#!/bin/bash
# Spider Origin: Iteration-based evolution
# Usage: LIMIT=200 bash origin.sh

set -e
export VERSION=iteration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../origin.sh"
