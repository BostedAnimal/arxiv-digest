@echo off
rem Temporary fast track: rate the last 10 already-harvested arXiv announcement days in one go.
rem Double-click again to continue where you stopped. Close this window (or press Ctrl+C) to stop.
title arXiv digest - catch-up
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\digest.exe" (
  echo Not installed yet. Run once:  python -m venv .venv  ^&^&  .venv\Scripts\pip install -e .
  pause
  exit /b 1
)
".venv\Scripts\digest.exe" catch-up
if errorlevel 1 pause
