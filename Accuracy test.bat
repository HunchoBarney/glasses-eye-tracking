@echo off
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo The accuracy test needs this folder's own Python. See "Install from source" in README.md.
  pause
  exit /b 1
)
echo The accuracy test is open in its own window. This window closes with it.
"%PY%" "%ROOT%tools\accuracy_test.py" %*
if errorlevel 1 pause
