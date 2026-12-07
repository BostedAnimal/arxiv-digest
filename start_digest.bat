@echo off
rem Double-click to fetch today's arXiv papers and open your digest in the browser.
rem Close this window (or press Ctrl+C) to stop it.
title arXiv digest
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\digest.exe" (
  echo Not installed yet. Run once:  python -m venv .venv  ^&^&  .venv\Scripts\pip install -e .
  pause
  exit /b 1
)
".venv\Scripts\digest.exe" start
if errorlevel 1 pause
