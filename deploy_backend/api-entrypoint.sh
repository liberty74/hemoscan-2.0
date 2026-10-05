#!/bin/sh
set -eu

echo "[api] Applying database migrations..."
alembic upgrade head

echo "[api] Starting HemoScan API..."
exec uvicorn hemoscan_backend.api.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --proxy-headers \
  --forwarded-allow-ips="*"

