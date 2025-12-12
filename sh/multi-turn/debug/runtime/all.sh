#!/bin/bash
# 分析所有训练方法
# 用法: LIMIT=200 bash all.sh [-v]
LIMIT=${LIMIT:-200} bash "$(dirname "$0")/analyze.sh" "$@"
