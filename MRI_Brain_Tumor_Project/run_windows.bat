@echo off
setlocal
cd /d "%~dp0"
title MRI Brain Tumor Project

echo ============================================================
echo  AI-Powered MRI Brain Tumor Detection
echo  Educational prototype only - NOT a medical diagnosis.
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [SETUP] Creating virtual environment with Python 3.12...
    py -3.12 --version >nul 2>&1
    if errorlevel 1 (
        echo.
        echo [ERROR] Python 3.12 was NOT found on this PC.
        echo TensorFlow needs Python 3.12. Python 3.15 will NOT work.
        echo.
        echo Please install Python 3.12 from:
        echo   https://www.python.org/downloads/release/python-3120/
        echo During install, tick "Add python.exe to PATH" and "py launcher".
        echo Then double-click run_windows.bat again.
        echo.
        pause
        exit /b 1
    )
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create .venv. See the message above.
        pause
        exit /b 1
    )
    echo [SETUP] Installing libraries - first time only, needs internet...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Library install failed. Check internet and run again.
        pause
        exit /b 1
    )
)

echo [RUN] Starting the app. Your browser will open automatically.
echo [RUN] To stop the app, close this window or press Ctrl+C.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
