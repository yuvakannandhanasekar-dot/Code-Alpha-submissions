@echo off
rem Prognos one-click launcher: installs what is missing, trains models on first run,
rem starts the server and opens the browser. Close this window (or Ctrl+C) to stop.
setlocal
cd /d "%~dp0"

set "PY=python"
where py >nul 2>nul && set "PY=py -3"

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>nul
if errorlevel 1 (
  echo Python 3.10 or newer is required: https://www.python.org/downloads/
  pause
  exit /b 1
)

%PY% -c "import flask, sklearn, xgboost, pypdf, rapidocr_onnxruntime, waitress" 2>nul
if errorlevel 1 (
  echo Installing requirements, one time only...
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Installing requirements failed.
    pause
    exit /b 1
  )
)

%PY% app.py --open %*
if errorlevel 1 pause
