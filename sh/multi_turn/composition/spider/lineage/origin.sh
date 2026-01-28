#!/bin/bash
# Spider Origin: Lineage-based evolution (with LLM critic)
# Usage: LIMIT=200 bash origin.sh

set -e
export VERSION=lineage
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../origin.sh"
