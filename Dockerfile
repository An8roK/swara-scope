# SwaraScope v0.7.1 — Lean CPU-Only Cloud Run Public Showcase Image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SWARASCOPE_PUBLIC_DEMO=1 \
    SWARASCOPE_CACHE_DIR=/app/deploy_bundle/cache \
    SWARASCOPE_DATA_DIR=/app/deploy_bundle/data \
    NUMBA_CACHE_DIR=/tmp/numba_cache

WORKDIR /app

# libsndfile1 provides FLAC/MP3/OGG/WAV decoding for soundfile
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-cloud.txt /app/requirements-cloud.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements-cloud.txt

COPY core /app/core
COPY app /app/app
COPY deploy_bundle /app/deploy_bundle

# Build-time ABI check: verify gamaka_challenger.pkl unpickles & predicts cleanly under container
# scikit-learn; if pickle ABI differs, retrain cleanly from bundled annotations.jsonl + cache.
RUN python -c "from app.analysis import verify_or_retrain_bundle_model; print('Challenger verified:', verify_or_retrain_bundle_model('/app/deploy_bundle'))"

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
