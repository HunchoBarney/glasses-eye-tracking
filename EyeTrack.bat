@echo off
setlocal
set "ROOT=%~dp0"
set "PYW=%ROOT%.venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
  echo EyeTrack needs the project venv with PySide6. Run once in this folder:
  echo   py -3.13 -m venv .venv
  echo   .venv\Scripts\python -m pip install -r requirements-app.txt
  echo   .venv\Scripts\python tools\verify.py --configuration Release
  pause
  exit /b 1
)
start "" "%PYW%" "%ROOT%tools\eyetrack.pyw" %*
