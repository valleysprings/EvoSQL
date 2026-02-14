#!/bin/bash
# Bird Origin: Lineage-Adaptive evolution (Critic-guided auxiliary SQL)
# Usage: LIMIT=200 bash run_lineage_adaptive.sh

set -e
export VERSION=adaptive
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../origin.sh"
