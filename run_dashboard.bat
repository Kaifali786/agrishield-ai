@echo off
title AgriShield-AI Launcher
cd /d "%~dp0"
echo ====================================================
echo Starting AgriShield-AI Interactive Dashboard...
echo ====================================================

:: Define target user python path
set USER_PYTHON="C:\Users\MUHAMMAD KAIF\AppData\Local\Python\pythoncore-3.14-64\python.exe"

if exist %USER_PYTHON% (
    echo [INFO] Detected Python 3.14 at absolute path. Starting server...
    %USER_PYTHON% -m streamlit run app/dashboard.py
) else (
    echo [INFO] Falling back to default system 'python'...
    python -m streamlit run app/dashboard.py
)

:: Catch execution errors and hold window open
if %ERRORLEVEL% neq 0 (
    echo.
    echo ====================================================
    echo [ERROR] Streamlit failed to launch.
    echo Common reasons:
    echo 1. Dependencies are not installed (run 'pip install -r requirements.txt')
    echo 2. Python is not in your PATH.
    echo ====================================================
    echo.
    pause
)
