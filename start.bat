@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   red-classics-rag (马列毛经典溯源分析) - 一键启动 (Windows)
echo ============================================================
echo.

where docker >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Docker。请先安装并启动 Docker Desktop：
    echo        https://www.docker.com/products/docker-desktop/
    echo.
    pause
    exit /b 1
)

docker info >nul 2>nul
if errorlevel 1 (
    echo [错误] Docker Desktop 尚未运行。请先打开 Docker Desktop 等待就绪后重试。
    echo.
    pause
    exit /b 1
)

if not defined APP_PORT if exist .env call :load_env_port
if not defined APP_PORT set "APP_PORT=8000"

echo [1/3] 正在启动 PostgreSQL (pgvector) 与 Web 应用容器（首次构建约需 1-3 分钟）...
docker compose --profile full up -d --build
if errorlevel 1 (
    echo.
    echo [错误] 容器启动失败，请检查上方报错信息（或检查网络/镜像源设置）。
    pause
    exit /b 1
)

echo.
echo [2/3] 正在等待数据库迁移与后端服务就绪 (http://localhost:!APP_PORT!/health) ...
set READY=0
for /L %%i in (1,1,45) do (
    curl.exe --noproxy "*" -fsS http://localhost:!APP_PORT!/health >nul 2>nul
    if not errorlevel 1 (
        set READY=1
        goto :ready
    )
    timeout /t 2 /nobreak >nul
)

:ready
if "!READY!"=="1" (
    echo [3/3] 启动成功！正在为你打开浏览器：http://localhost:!APP_PORT!
    start "" http://localhost:!APP_PORT!
    echo.
    echo 提示：
    echo   - 首次进入页面后，在弹窗内选择任意大模型厂商并粘贴 API Key 即可开始使用。
    echo   - 如需停止服务，双击 stop.bat 即可（已入库文献与对话记录会自动保留）。
    echo.
) else (
    echo [警告] 等待超时，容器可能仍在初始化中。你可以稍后手动访问 http://localhost:!APP_PORT!
    echo        或运行 "docker compose --profile full logs -f app" 查看启动日志。
    echo.
)
pause
exit /b 0

:load_env_port
setlocal disabledelayedexpansion
set "_PORT="
for /f "tokens=1,* delims==" %%A in ('findstr /b /i "APP_PORT=" ".env" 2^>nul') do set "_PORT=%%B"
if not defined _PORT endlocal & exit /b 0
for /f "tokens=1 delims=#	 " %%P in ("%_PORT%") do set "_PORT=%%~P"
endlocal & set "APP_PORT=%_PORT%"
exit /b 0
