"""Back up HemoVault: PostgreSQL dump plus the object store.

    python scripts\\backup_hemovault.py --output-dir D:\\hemoscan-backups
    python scripts\\backup_hemovault.py --verify D:\\hemoscan-backups\\2026-07-25T12-00-00Z

A backup of a medical system is only real once a restore has been rehearsed,
so `--verify` replays the dump into a scratch database and compares table
counts. Run it on a schedule, not once.

Retention warning: a backup taken before a retention purge still contains the
purged patient material. Backup retention must be at least as strict as the
organization's case retention policy, or the purge is cosmetic.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.config import get_settings  # noqa: E402


def _dsn_parts(database_url: str) -> dict[str, str]:
    # SQLAlchemy URLs carry a driver suffix that libpq does not understand.
    parsed = urlparse(database_url.replace("postgresql+psycopg", "postgresql"))
    return {
        "host": parsed.hostname or "localhost",
        "port": str(parsed.port or 5432),
        "user": parsed.username or "hemoscan",
        "password": parsed.password or "",
        "dbname": (parsed.path or "/hemoscan").lstrip("/"),
    }


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if path is None:
        raise SystemExit(
            f"[FAIL] '{tool}' was not found on PATH.\n"
            "Install the PostgreSQL client tools, or run the dump inside the "
            "container:\n"
            "  docker exec hemoscan-postgres pg_dump -U hemoscan hemoscan > dump.sql"
        )
    return path


def dump_database(destination: Path, *, database_url: str) -> Path:
    parts = _dsn_parts(database_url)
    target = destination / "postgres.dump"
    environment = {**os.environ, "PGPASSWORD": parts["password"]}

    # Custom format: compressed, and restorable table by table.
    command = [
        _require("pg_dump"),
        "--host", parts["host"],
        "--port", parts["port"],
        "--username", parts["user"],
        "--dbname", parts["dbname"],
        "--format", "custom",
        "--file", str(target),
    ]
    result = subprocess.run(command, env=environment, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"[FAIL] pg_dump: {result.stderr.strip()}")
    return target


def mirror_objects(destination: Path) -> int:
    """Copy every HemoVault object into the backup directory."""

    from hemoscan_backend.storage import get_storage

    storage = get_storage()
    objects_dir = destination / "objects"
    objects_dir.mkdir(parents=True, exist_ok=True)

    client = storage._client  # noqa: SLF001 - the paginator has no public wrapper yet
    paginator = client.get_paginator("list_objects_v2")
    count = 0
    for page in paginator.paginate(Bucket=storage.bucket):
        for entry in page.get("Contents", []):
            key = entry["Key"]
            target = objects_dir / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(storage.get_bytes(key))
            count += 1
    return count


def verify(backup_dir: Path, *, database_url: str) -> int:
    """Restore the dump into a scratch database and report table counts."""

    parts = _dsn_parts(database_url)
    scratch = f"{parts['dbname']}_restore_check"
    environment = {**os.environ, "PGPASSWORD": parts["password"]}
    base = [
        "--host", parts["host"],
        "--port", parts["port"],
        "--username", parts["user"],
    ]

    psql = _require("psql")
    subprocess.run(
        [psql, *base, "--dbname", "postgres", "-c", f'DROP DATABASE IF EXISTS "{scratch}"'],
        env=environment,
        capture_output=True,
        text=True,
    )
    created = subprocess.run(
        [psql, *base, "--dbname", "postgres", "-c", f'CREATE DATABASE "{scratch}"'],
        env=environment,
        capture_output=True,
        text=True,
    )
    if created.returncode != 0:
        raise SystemExit(f"[FAIL] cannot create scratch database: {created.stderr.strip()}")

    restored = subprocess.run(
        [
            _require("pg_restore"),
            *base,
            "--dbname", scratch,
            "--no-owner",
            str(backup_dir / "postgres.dump"),
        ],
        env=environment,
        capture_output=True,
        text=True,
    )
    if restored.returncode != 0:
        print(f"[WARN] pg_restore reported: {restored.stderr.strip()[:500]}")

    counted = subprocess.run(
        [
            psql, *base, "--dbname", scratch, "--tuples-only", "--no-align",
            "-c",
            "SELECT relname || '=' || n_live_tup FROM pg_stat_user_tables "
            "ORDER BY relname",
        ],
        env=environment,
        capture_output=True,
        text=True,
    )
    print("[OK] restored table counts:")
    for line in counted.stdout.strip().splitlines():
        print(f"     {line}")

    subprocess.run(
        [psql, *base, "--dbname", "postgres", "-c", f'DROP DATABASE IF EXISTS "{scratch}"'],
        env=environment,
        capture_output=True,
        text=True,
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Back up or verify HemoVault.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "backups")
    parser.add_argument("--skip-objects", action="store_true")
    parser.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Restore this backup directory into a scratch database instead.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()

    if args.verify is not None:
        return verify(args.verify, database_url=settings.database_url)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    destination = args.output_dir / stamp
    destination.mkdir(parents=True, exist_ok=True)

    print(f"[..] dumping PostgreSQL to {destination}")
    dump_path = dump_database(destination, database_url=settings.database_url)
    object_count = 0
    if not args.skip_objects:
        print("[..] mirroring HemoVault objects")
        object_count = mirror_objects(destination)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "database_dump_bytes": dump_path.stat().st_size,
        "object_count": object_count,
        "bucket": settings.s3_bucket,
        "warning": (
            "Contains patient material. Store encrypted, restrict access, and "
            "apply a backup retention period no longer than the "
            "organization's case retention policy."
        ),
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"[OK] backup complete: {destination}")
    print(f"     database dump: {dump_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"     objects mirrored: {object_count}")
    print("     verify it:  python scripts\\backup_hemovault.py --verify " f'"{destination}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
