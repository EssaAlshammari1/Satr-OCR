@echo off
title Training the CNN
cd /d "%~dp0"
echo.
echo  This trains the CNN on every dataset: Arabic and English, printed and handwritten.
echo.
echo  - It takes about 3 hours on this PC. Keep the PC awake.
echo  - You can close this window at any time. Run it again and it continues from there.
echo  - The website keeps using the old model until this finishes.
echo.
choice /m "Start or continue training"
if errorlevel 2 exit /b
"%USERPROFILE%\essa-ocr\venv\Scripts\python.exe" -u -m ocr.train --scratch
pause
