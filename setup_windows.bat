@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo [Smart Light] Creating virtual environment...
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 -m venv .venv
) else (
  python -m venv .venv
)
if errorlevel 1 (echo [ERROR] Cannot create venv. Install Python 3.10+ and enable PATH.& pause & exit /b 1)
echo [Smart Light] Installing dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (echo [ERROR] Dependency install failed. Check Internet and Python version.& pause & exit /b 1)
echo [Smart Light] Downloading YOLOv8n AI model (first time only)...
".venv\Scripts\python.exe" download_ai_model.py
if errorlevel 1 (
  echo [WARNING] AI download failed. Run cai_ai_model_windows.bat when online.
  echo [WARNING] MANUAL still works. AUTO is blocked until YOLO is ready.
)
echo [Smart Light] Downloading offline Vietnamese speech model (~32 MB)...
".venv\Scripts\python.exe" download_voice_model.py
if errorlevel 1 (
  echo [WARNING] Offline voice model unavailable. Run this command when online:
  echo [WARNING] .venv\Scripts\python.exe download_voice_model.py
)
echo [OK] Setup done. Run start_windows.bat
pause
