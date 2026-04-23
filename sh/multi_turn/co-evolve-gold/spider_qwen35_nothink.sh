#!/bin/bash
set -e
export TEACHER_MODE=gold
bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../co-evolve/spider_qwen35_nothink.sh" "$@"
