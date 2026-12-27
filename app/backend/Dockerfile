# syntax=docker/dockerfile:1
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/src

# libgomp1 is required by LightGBM at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Run as non-root user
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY app/backend/requirements-api.txt /app/requirements-api.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements-api.txt

# Copy source code ONLY — never raw data, secrets, or large model artifacts
COPY pyproject.toml /app/pyproject.toml
COPY src/ /app/src/
COPY app/backend/ /app/app/backend/
COPY configs/ /app/configs/
COPY reports/eda_stats.json /app/reports/eda_stats.json
COPY reports/MASTER_RESULTS.md /app/reports/MASTER_RESULTS.md
COPY reports/capstone_analysis_summary.json /app/reports/capstone_analysis_summary.json

RUN mkdir -p /app/artifacts/serve /app/backups \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# Run Alembic migrations, idempotent seed, then start Uvicorn
CMD ["sh", "-c", "alembic -c app/backend/alembic.ini upgrade head && python -m app.backend.seed && exec uvicorn app.backend.main:app --host 0.0.0.0 --port 8000"]
