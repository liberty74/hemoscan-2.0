#!/bin/sh
set -eu

DEPLOY_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
PROJECT_DIR="$(CDPATH= cd -- "$DEPLOY_DIR/.." && pwd)"
ENV_FILE="$DEPLOY_DIR/.env.production"

fail() {
  echo "[preflight] ERROR: $*" >&2
  exit 1
}

command -v docker >/dev/null 2>&1 || fail "Docker is not installed."
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is not installed."
command -v python3 >/dev/null 2>&1 || fail "Python 3 is required for model verification."
[ -f "$ENV_FILE" ] || fail "Create deploy_backend/.env.production from .env.production.example."

if grep -q "CHANGE_ME" "$ENV_FILE"; then
  fail ".env.production still contains CHANGE_ME placeholders."
fi

chmod 600 "$ENV_FILE"

echo "[preflight] Checking the 14 registered model checkpoints and hashes..."
PROJECT_DIR="$PROJECT_DIR" python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path

root = Path(os.environ["PROJECT_DIR"])
registry_path = root / "configs" / "model_registry.json"
registry = json.loads(registry_path.read_text(encoding="utf-8"))

def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def directory_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        relative = item.relative_to(path).as_posix().encode("utf-8")
        file_digest = bytes.fromhex(file_hash(item))
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(item.stat().st_size.to_bytes(8, "big"))
        digest.update(file_digest)
    return digest.hexdigest()

errors = []
for model in registry["models"]:
    checkpoint = root / model["checkpoint_path"]
    expected = model["checkpoint_sha256"]
    if not checkpoint.exists():
        errors.append(f'{model["model_id"]}: missing {checkpoint}')
        continue
    actual = (
        directory_hash(checkpoint)
        if model.get("checkpoint_type") == "directory"
        else file_hash(checkpoint)
    )
    if actual != expected:
        errors.append(
            f'{model["model_id"]}: SHA-256 mismatch '
            f'(expected {expected}, got {actual})'
        )
    else:
        print(f'  OK {model["model_id"]}')

if errors:
    print("\n".join(f"  ERROR {error}" for error in errors))
    raise SystemExit(1)

print(f"[preflight] All {len(registry['models'])} model checkpoints are present and verified.")
PY

echo "[preflight] Validating Docker Compose..."
docker compose \
  --env-file "$ENV_FILE" \
  -f "$DEPLOY_DIR/docker-compose.prod.yml" \
  config --quiet

echo "[preflight] Ready to deploy."
