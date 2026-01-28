#!/bin/bash
# Spider GRPO: Lineage-Adaptive evolution (Critic-guided auxiliary SQL)
# Usage: LIMIT=200 bash grpo.sh

set -e
export VERSION=adaptive
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../grpo.sh"
