@echo off
rem One-click start for Windows: double-click this file.
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10 or newer from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating a private Python environment, first run only ...
  python -m venv .venv
)
call ".venv\Scripts\activate.bat"

python -c "import cv2, numpy; cv2.aruco" >nul 2>nul
if errorlevel 1 (
  echo Installing packages, first run only ...
  python -m pip install -r requirements.txt
)

if not exist "web\vendor\three.module.js" (
  echo Downloading the 3D library once so the demo also works offline ...
  python get_three.py
)

echo.
echo Starting Maze Rover - the browser opens by itself. Close this window to stop.
python server.py
pause
