FROM python:3.12-slim

# Prevent Python from writing .pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/backend

WORKDIR /app

# Install runtime dependencies (curl for healthchecks, git + ca-certificates for GitHub tree fallback)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies (cached build layer)
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt && pip check

# Create persistent SQLite data, cache, and backup mount points cleanly
RUN mkdir -p /app/data /app/.cache/fastembed /app/backups
ENV FASTEMBED_CACHE_PATH=/app/.cache/fastembed

# Copy backend application source
COPY backend/ /app/backend/

EXPOSE 8000

# Production single-worker Uvicorn without auto-reload (preserves in-process telemetry & bounded ONNX RAM)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--app-dir", "backend"]
