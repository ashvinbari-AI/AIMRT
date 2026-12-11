@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe hold_share.py %*
pause
