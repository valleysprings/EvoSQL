#!/bin/bash
# 分析 drgrpo 训练的所有模型
# 用法: LIMIT=200 bash drgrpo.sh [-v]
LIMIT=${LIMIT:-200} bash "$(dirname "$0")/analyze.sh" --compare --training drgrpo "$@"
