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

# Build-time ABI & latency gate: verify gamaka_challenger.pkl unpickles/predicts cleanly AND
# confirm pre-baked UMAP explorer caches hydrate in < 2.0 s under SWARASCOPE_PUBLIC_DEMO=1.
RUN python -c "from app.analysis import verify_or_retrain_bundle_model, verify_prebuilt_clusters_latency; print('Challenger verified:', verify_or_retrain_bundle_model('/app/deploy_bundle')); print('Prebuilt UMAP gate (s):', verify_prebuilt_clusters_latency('/app/deploy_bundle', max_seconds=2.0))"

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
