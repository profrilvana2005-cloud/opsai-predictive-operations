@echo off
title OpsAI - Predictive Operations
cd /d "%~dp0"
echo ============================================================
echo   OpsAI - Predictive AI and Anomaly Detection System
echo ============================================================
set PY=python
where python >nul 2>nul
if errorlevel 1 (
  where py >nul 2>nul
  if not errorlevel 1 set PY=py -3
)
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or 3.12 from https://www.python.org/downloads/
  echo IMPORTANT: tick "Add python.exe to PATH" during installation, then run this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating virtual environment...
  %PY% -m venv .venv
)
echo [2/3] Installing libraries (first time takes a few minutes)...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q
if errorlevel 1 (
  echo Library installation failed. Check your internet connection and try again.
  pause
  exit /b 1
)
echo [3/3] Starting the app... the browser will open at http://127.0.0.1:8000
".venv\Scripts\python.exe" run_app.py
pause
