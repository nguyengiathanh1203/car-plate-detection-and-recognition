@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first to install Python libraries for this folder.
  if /I not "%~1"=="--no-pause" pause
  exit /b 1
)
echo Open http://127.0.0.1:8000 in your browser. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn backend.src.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
  echo If port 8000 is in use, stop the previous server before starting again.
  if /I not "%~1"=="--no-pause" pause
  exit /b 1
)
