@echo off
chcp 65001 > nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Please run setup_windows.bat first.
  pause
  exit /b 1
)
echo Smart Light is available at http://127.0.0.1:5000
start "" "http://127.0.0.1:5000"
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
