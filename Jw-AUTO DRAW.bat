@echo off
rem Double-click: opens Jw-AUTO DRAW in its own window (falls back to the browser if pywebview is missing). Close this window to stop.
rem First run: if the required parts (requirements.txt) are not installed, they are installed automatically (needs internet, once).
title Jw-AUTO DRAW
set "PY=%LOCALAPPDATA%\Microsoft\WindowsApps\py.exe"
if not exist "%PY%" set "PY=py"
"%PY%" -3.13 -I -c "import cv2, numpy, shapely, PIL, ezjww, pypdfium2, pypdf, reportlab, webview, rapidocr_onnxruntime" >nul 2>nul
if errorlevel 1 (
  echo First start: installing the required parts. This takes a few minutes. Please wait...
  "%PY%" -3.13 -m pip install -r "%~dp0requirements.txt"
  if errorlevel 1 (
    echo.
    echo Could not install the required parts. Check the internet connection and run this file again.
    pause
    exit /b 1
  )
)
"%PY%" -3.13 -I "%~dp0scripts\autodraw_window.py"
pause
