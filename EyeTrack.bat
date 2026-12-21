@echo off
setlocal
set "ROOT=%~dp0"
set "PYW=%ROOT%.venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
  echo This is the source folder. To use EyeTrack, get the Windows app ZIP.
  echo Right-click it, choose Extract All, then open EyeTrack in the new folder.
  echo.
  echo Developers: see README.md for source setup or tools\portable for packaging.
  pause
  exit /b 1
)
start "" "%PYW%" "%ROOT%tools\eyetrack.pyw" %*
