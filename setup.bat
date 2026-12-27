@echo off
rem Only needed on a new PC, or to repair the installation.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\essa-ocr\venv"
if exist "%VENV%\Scripts\python.exe" goto :packages
set "PYTHON="
py -3.13 -c "pass" >nul 2>nul && set "PYTHON=py -3.13"
if not defined PYTHON python -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))" >nul 2>nul && set "PYTHON=python"
if not defined PYTHON (
  echo Python 3.13 is needed. Install it from https://www.python.org/downloads/ or the Microsoft Store,
  echo then double-click setup.bat again.
  pause
  exit /b 1
)
%PYTHON% -m venv "%VENV%" || goto :failed
:packages
set "TORCH=https://download.pytorch.org/whl/cpu"
where nvidia-smi >nul 2>nul && set "TORCH=https://download.pytorch.org/whl/cu126"
"%VENV%\Scripts\python.exe" -m pip install torch --index-url %TORCH% || goto :failed
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt || goto :failed
echo.
echo Setup finished. Double-click start_website.bat to begin.
pause
exit /b 0
:failed
echo.
echo Setup did not finish. Read the message above.
pause
exit /b 1
