#!/bin/bash
# 分析 grpo 训练的所有模型
# 用法: LIMIT=200 bash grpo.sh [-v]
LIMIT=${LIMIT:-200} bash "$(dirname "$0")/analyze.sh" --compare --training grpo "$@"
