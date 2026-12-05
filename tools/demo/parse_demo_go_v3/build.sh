#!/usr/bin/env bash
# 编译 CS:GO parse_demo_go（v3）二进制文件（用法：bash tools/demo/parse_demo_go_v3/build.sh）。
set -e
cd "$(dirname "$0")"
echo "Fetching dependencies..."
go mod tidy
echo "Building..."
go build -o parse_demo_go .
echo "Done: $(pwd)/parse_demo_go"
