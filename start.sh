#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================================"
echo "  red-classics-rag (马列毛经典溯源分析) - 一键启动 (Linux/macOS)"
echo "============================================================"
echo

if ! command -v docker >/dev/null 2>&1; then
  echo "[错误] 未检测到 Docker，请先安装 Docker / Docker Desktop。"
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "[错误] Docker 服务未运行，请先启动 Docker 后重试。"
  exit 1
fi

APP_PORT="${APP_PORT:-}"
if [ -z "$APP_PORT" ] && [ -f .env ]; then
  APP_PORT="$(grep -E '^APP_PORT=' .env | tail -n 1 | cut -d= -f2- | cut -d'#' -f1 | tr -d '[:space:]\"'\''' || true)"
fi
APP_PORT="${APP_PORT:-8000}"

echo "[1/3] 正在启动 PostgreSQL (pgvector) 与 Web 应用容器（首次构建约需 1-3 分钟）..."
docker compose --profile full up -d --build

echo
echo "[2/3] 正在等待数据库迁移与后端服务就绪 (http://localhost:${APP_PORT}/health) ..."
READY=0
for _ in $(seq 1 45); do
  if curl --noproxy "*" -fsS "http://localhost:${APP_PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 2
done

if [ "$READY" -eq 1 ]; then
  echo "[3/3] 启动成功！访问地址：http://localhost:${APP_PORT}"
  if command -v open >/dev/null 2>&1; then
    open "http://localhost:${APP_PORT}" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
    xdg-open "http://localhost:${APP_PORT}" >/dev/null 2>&1 || true
  fi
  echo
  echo "提示：如需停止服务，运行 ./stop.sh（已入库文献与对话记录会自动保留）。"
else
  echo "[警告] 等待超时，容器可能仍在初始化中。可运行："
  echo "       docker compose --profile full logs -f app"
fi
