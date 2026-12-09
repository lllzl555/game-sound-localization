@echo off
setlocal
set "PYTHONHOME="
set "SOUND_PROJECT_PORTABLE=1"
set "PYTHONPATH=%~dp0portability;%~dp0"
set "PYTHONNOUSERSITE=1"
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
  echo Python environment is missing. Please run install.ps1 first.
  pause
  exit /b 1
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0run_capture.py" localize-gui
