#!/bin/bash
# Bird Origin: Lineage-based evolution (with LLM critic)
# Usage: LIMIT=200 bash run_lineage.sh

set -e
export VERSION=lineage
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../origin.sh"
