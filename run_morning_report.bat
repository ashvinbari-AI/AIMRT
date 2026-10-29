@echo off
REM Usage: run_morning_report.bat [prepare|preopen|postopen|train|status]   (default: preopen)
REM Used by Windows Task Scheduler. Output is appended to data\logs\scheduled_YYYYMMDD.log
setlocal
cd /d "%~dp0"
set MODE=%1
if "%MODE%"=="" set MODE=preopen
if not exist .venv\Scripts\python.exe (
  echo Run setup_windows.bat first.
  exit /b 1
)
if not exist data\logs mkdir data\logs
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set TODAY=%%i
set LOG=data\logs\scheduled_%TODAY%.log
set EXTRA=--scheduled
if /I "%MODE%"=="prepare" set EXTRA=--train-if-stale
if /I "%MODE%"=="train" set EXTRA=
if /I "%MODE%"=="status" set EXTRA=
set PYTHONIOENCODING=utf-8
echo ==== %DATE% %TIME% run_morning_report %MODE% ==== >> "%LOG%"
.venv\Scripts\python.exe backend\run_report.py %MODE% %EXTRA% >> "%LOG%" 2>&1
set RC=%ERRORLEVEL%
echo ==== exit code %RC% ==== >> "%LOG%"
exit /b %RC%
