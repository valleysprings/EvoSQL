#!/bin/bash
# 对比 origin 训练的所有 checkpoint
# 用法: LIMIT=200 bash origin.sh
LIMIT=${LIMIT:-200} bash "$(dirname "$0")/compare.sh" --filter-training origin --no-eval "$@"
