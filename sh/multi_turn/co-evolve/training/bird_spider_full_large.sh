#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_GROUP=large exec bash "${SCRIPT_DIR}/bird_spider_full.sh" "$@"
