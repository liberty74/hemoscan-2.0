#!/bin/sh
set -eu

DEPLOY_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ENV_FILE="$DEPLOY_DIR/.env.production"
COMPOSE_FILE="$DEPLOY_DIR/docker-compose.prod.yml"

"$DEPLOY_DIR/scripts/preflight.sh"

echo "[deploy] Building API and CPU Twin Brain worker..."
docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" build

echo "[deploy] Starting HemoScan backend..."
docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" up -d

echo "[deploy] Current service status:"
docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" ps

echo
echo "[deploy] Follow startup logs with:"
echo "docker compose --env-file deploy_backend/.env.production -f deploy_backend/docker-compose.prod.yml logs -f api worker"

