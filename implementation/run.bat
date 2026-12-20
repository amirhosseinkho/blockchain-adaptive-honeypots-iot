@echo off
rem Double-click to run the whole experiment; results go to the results\ folder.
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

python -c "import numpy, pandas, sklearn, torch, matplotlib, cryptography" 2>nul
if errorlevel 1 (
  echo Installing required packages...
  python -m pip install -r requirements.txt
)

python main.py %*
echo.
echo Results are in: %~dp0results
pause
