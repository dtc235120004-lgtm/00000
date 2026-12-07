@echo off
chcp 65001 > nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" download_ai_model.py
) else (
    py -3 download_ai_model.py
)
if errorlevel 1 (
  echo [ERROR] Khong tai duoc model. Kiem tra Internet hoac xem HUONG_DAN_AI_ROI.txt
) else (
  echo [OK] AI da san sang; hay khoi dong lai ung dung Smart Light.
)
pause
