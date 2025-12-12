#!/bin/bash
# 对比 v3 方法的所有 checkpoint
# 用法: LIMIT=200 bash v3.sh
LIMIT=${LIMIT:-200} bash "$(dirname "$0")/compare.sh" --filter-method v3 --no-eval "$@"
