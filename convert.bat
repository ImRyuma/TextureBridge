@echo off
rem Drag .spp files onto this file. The first run installs the Python packages it needs.
setlocal
set "VENV=%~dp0.venv"
if not exist "%VENV%\ready" (
    python -m venv "%VENV%" && "%VENV%\Scripts\python.exe" -m pip install -q -r "%~dp0requirements.txt" && echo ok>"%VENV%\ready"
)
if exist "%VENV%\ready" "%VENV%\Scripts\python.exe" "%~dp0convert.py" %*
pause
