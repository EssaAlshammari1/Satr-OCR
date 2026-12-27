@echo off
title ESSA reader
cd /d "%~dp0"
if not exist "%USERPROFILE%\essa-ocr\venv\Scripts\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
"%USERPROFILE%\essa-ocr\venv\Scripts\python.exe" web\app.py
pause
