@echo off
REM One-click start: builds (first time) and runs API + dashboard + daily scheduler in Docker.
cd /d "%~dp0"
docker info >nul 2>nul || (echo Docker Desktop is not running. Start Docker Desktop, wait for it to be ready, then run this again. & pause & exit /b 1)
docker compose up -d --build || (pause & exit /b 1)
echo.
echo Running. Open http://localhost:8765   (stop with: docker compose down)
start "" http://localhost:8765
