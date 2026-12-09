@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "TCL_LIBRARY="
set "TK_LIBRARY="
set "SOUND_PROJECT_PORTABLE=1"
set "PYTHONPATH=%~dp0portability;%~dp0"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Create .venv and install the listed requirements first.
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -X utf8 %*
exit /b %ERRORLEVEL%
