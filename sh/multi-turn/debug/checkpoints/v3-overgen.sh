#!/bin/bash
# 对比 v3-overgen 方法的所有 checkpoint
# 用法: LIMIT=200 bash v3-overgen.sh
LIMIT=${LIMIT:-200} bash "$(dirname "$0")/compare.sh" --filter-method v3-overgen --no-eval "$@"
