#!/usr/bin/env bash
# OpsAI - start script for macOS / Linux
cd "$(dirname "$0")"
PY=python3; command -v python3 >/dev/null || PY=python
if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Creating virtual environment..."; $PY -m venv .venv || exit 1
fi
echo "[2/3] Installing libraries (first time takes a few minutes)..."
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt -q || { echo "Install failed"; exit 1; }
echo "[3/3] Starting the app at http://127.0.0.1:8000"
.venv/bin/python run_app.py
