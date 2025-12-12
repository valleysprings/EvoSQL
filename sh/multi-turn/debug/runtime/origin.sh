#!/bin/bash
# 分析 origin 训练的所有模型
# 用法: LIMIT=200 bash origin.sh [-v]
LIMIT=${LIMIT:-200} bash "$(dirname "$0")/analyze.sh" --compare --training origin "$@"
