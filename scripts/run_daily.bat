@echo off
REM Daily run for Windows. Schedule with Task Scheduler (see README "Scheduling").
cd /d "%~dp0.."
if not exist logs mkdir logs
call .venv\Scripts\activate.bat
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set TODAY=%%i
python -m insider_bot run-daily %* >> "logs\%TODAY%.log" 2>&1
