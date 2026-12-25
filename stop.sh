#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "正在停止 red-classics-rag (马列毛经典溯源分析) 服务（已入库数据卷将保留）..."
docker compose --profile full down
echo "服务已停止。下次运行 ./start.sh 即可恢复运行。"
