# File: Dockerfile | Tharollo AI API (FastAPI + ONNX Runtime + shared case store). No PyTorch at runtime.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    THAROLLO_MODEL_DIR=/app/artifacts/final_models \
    THAROLLO_DATASET_PATH=/app/artifacts/Cleaned_Master_Dataset.csv \
    THAROLLO_SQLITE_PATH=/app/data/tharollo.db

WORKDIR /app
COPY Tharollo_AI/backend/requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# Serving artifacts only (sentence_encoder/ is build-time and excluded by .dockerignore).
COPY ["AIWhisperers_project/backend/model notebook/AI whisper EDA data/final_models", "/app/artifacts/final_models"]
COPY ["AIWhisperers_project/backend/model notebook/AI whisper EDA data/Cleaned_Master_Dataset.csv", "/app/artifacts/Cleaned_Master_Dataset.csv"]
COPY Tharollo_AI/backend /app/backend

# /app/data holds a SQLite fallback only when DATABASE_URL is unset (not persistent: use Postgres in production).
RUN useradd --create-home --uid 10001 app && mkdir -p /app/data && chown app:app /app/data
USER app

EXPOSE 8000
# Render (and most hosts) set $PORT. --proxy-headers makes per-client rate limits use the real client IP.
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
