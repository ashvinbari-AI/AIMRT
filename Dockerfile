# Indian Market Intelligence AI - single container: API + dashboard + daily scheduler
# Build:  docker compose up -d --build      Open: http://localhost:8765

# ---- 1) build the React/TypeScript dashboard
FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2) Python runtime
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Kolkata PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt tzdata
COPY backend/ backend/
COPY --from=web /web/dist frontend/dist
RUN useradd --create-home --uid 1000 imi && mkdir -p /app/data && chown -R imi /app
USER imi
EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=8)"
CMD ["python", "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
