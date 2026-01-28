#!/bin/bash
# Spider Origin: Lineage-Adaptive evolution (Critic-guided auxiliary SQL)
# Usage: LIMIT=200 bash origin.sh

set -e
export VERSION=adaptive
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../origin.sh"
