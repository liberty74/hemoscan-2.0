#!/bin/sh
set -eu

DEPLOY_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ENV_FILE="$DEPLOY_DIR/.env.production"
COMPOSE_FILE="$DEPLOY_DIR/docker-compose.prod.yml"
BACKUP_DIR="$DEPLOY_DIR/backups"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"

[ -f "$ENV_FILE" ] || {
  echo "Missing deploy_backend/.env.production" >&2
  exit 1
}

mkdir -p "$BACKUP_DIR"
set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

DATABASE_BACKUP="$BACKUP_DIR/postgres_$TIMESTAMP.sql.gz"

echo "[backup] Exporting PostgreSQL to $DATABASE_BACKUP"
docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" exec -T postgres \
  pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists \
  | gzip -9 > "$DATABASE_BACKUP"

sha256sum "$DATABASE_BACKUP" > "$DATABASE_BACKUP.sha256"
echo "[backup] Database backup and SHA-256 manifest created."
echo "[backup] HemoVault objects remain in the versioned MinIO volume; back up"
echo "         the VM block volume separately before a pilot."

