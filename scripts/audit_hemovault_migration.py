"""Read-only inventory of old object keys; never copies, updates or deletes data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan_backend.db.base import SessionLocal  # noqa: E402
from hemoscan_backend.services.storage_inventory import inventory_storage_keys  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant-id", help="Optional scope; global inventory catches cross-tenant collisions.")
    parser.add_argument("--summary", action="store_true", help="Print counts without case identifiers or object keys.")
    args = parser.parse_args()
    try:
        with SessionLocal() as session:
            report = inventory_storage_keys(session, tenant_id=args.tenant_id)
            # Closing without commit preserves the read-only contract.
    except SQLAlchemyError:
        print("Cannot read HemoVault metadata. Check database availability and migrations.", file=sys.stderr)
        return 2
    if args.summary:
        report = {key: value for key, value in report.items() if key not in {"records", "collisions"}}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["migration_records"] or report["colliding_keys"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
