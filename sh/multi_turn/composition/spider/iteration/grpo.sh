#!/bin/bash
# Spider GRPO: Iteration-based evolution
# Usage: LIMIT=200 bash grpo.sh

set -e
export VERSION=iteration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/../grpo.sh"
