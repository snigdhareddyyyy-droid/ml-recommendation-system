# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    RECSYS_LOG_LEVEL=INFO \
    RECSYS_SERVING_MANIFEST=/app/artifacts/serving_manifest.json

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serving.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    env -u PIP_NO_CACHE_DIR pip --timeout 90 --retries 5 install -r requirements-serving.txt

COPY pyproject.toml README.md LICENSE requirements.txt ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-deps . && useradd --create-home --uid 1000 appuser

USER 1000:1000
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/ready || exit 1

CMD ["uvicorn", "recsys.serving.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]
