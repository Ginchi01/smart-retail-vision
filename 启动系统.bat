@echo off
chcp 65001 >nul
title 智慧商超 AI 收银台
cd /d "%~dp0"

set PY=D:\ProgramData\Anaconda3\python.exe
if not exist "%PY%" set PY=python

echo ============================================================
echo   智慧商超 AI 收银台 启动中，首次启动加载模型约需 10 秒
echo   请保持本窗口打开，关闭窗口即停止服务
echo ============================================================
echo.

"%PY%" app\server.py --host 0.0.0.0 --port 8000 --arch densenet121

echo.
echo 服务已停止。按任意键关闭窗口。
pause >nul
