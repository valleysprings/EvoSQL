#!/bin/bash
# Spider GRPO: Lineage-based evolution
# Usage: LIMIT=200 bash grpo.sh

set -e
export VERSION=lineage
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../grpo.sh"
