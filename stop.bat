@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo 正在停止 red-classics-rag (马列毛经典溯源分析) 服务（已入库数据卷将保留）...
docker compose --profile full down
if errorlevel 1 (
    echo [错误] 停止失败，请确认 Docker Desktop 正在运行。
    pause
    exit /b 1
)
echo 服务已停止。下次双击 start.bat 即可恢复运行。
pause
