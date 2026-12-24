@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
if not exist .venv\Scripts\python.exe goto fail
fc /b requirements.txt .venv\installed.txt >nul 2>&1
if errorlevel 1 (
 .venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
 copy /y requirements.txt .venv\installed.txt >nul
)
.venv\Scripts\python.exe start.py
:fail
pause
