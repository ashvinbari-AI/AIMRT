@echo off
setlocal
cd /d "%~dp0"
echo === Indian Market Intelligence AI - setup ===
where py >nul 2>nul || (echo Python launcher "py" not found. Install Python 3.12 from python.org. & pause & exit /b 1)
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv || (echo Could not create venv with Python 3.12. & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements-dev.txt || (echo Dependency install failed. & pause & exit /b 1)
if not exist .env (
  copy .env.example .env >nul
  echo Created .env from .env.example. Add GEMINI_API_KEY there if you want optional AI explanations.
) else (
  echo Existing .env kept unchanged.
)
echo.
echo --- Syncing official NSE symbol list and building the liquid universe ---
python backend\sync_universe.py --liquid
echo --- Downloading history, holidays and training models (about 10 minutes) ---
python backend\run_report.py prepare --train-if-stale
echo --- Installing dashboard packages ---
where npm >nul 2>nul && (pushd frontend & call npm install & popd) || echo npm not found: install Node.js 20+ LTS, then run start_frontend.bat
echo.
echo Setup complete. Start start_backend.bat and start_frontend.bat in separate windows.
pause
