@echo off
setlocal
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
if not exist .env copy .env.example .env
echo.
echo Setup complete. Edit .env and add your Gemini API key, then run start_backend.bat and start_frontend.bat in separate terminals.
pause
