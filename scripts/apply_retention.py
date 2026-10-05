"""Apply the retention policy from the command line (for a scheduled task).

    python scripts\\apply_retention.py                 # dry run, reports only
    python scripts\\apply_retention.py --confirm       # actually purges

Defaults to a dry run: deleting patient material is irreversible, and a
scheduled job that silently destroys evidence on first run is a worse failure
than one that reports and waits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sqlalchemy import select  # noqa: E402

from hemoscan_backend.db.base import SessionLocal  # noqa: E402
from hemoscan_backend.db.models import Organization  # noqa: E402
from hemoscan_backend.services import retention  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Purge cases past their retention window.")
    parser.add_argument("--tenant-id", default=None, help="Limit to one organization.")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Actually delete. Without this flag the run only reports.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    with SessionLocal() as session:
        statement = select(Organization).where(Organization.is_active.is_(True))
        if args.tenant_id:
            statement = statement.where(Organization.tenant_id == args.tenant_id)
        organizations = session.execute(statement).scalars().all()

        if not organizations:
            print("No matching organizations.")
            return 0

        exit_code = 0
        for organization in organizations:
            if organization.retention_days is None:
                print(f"[..] {organization.tenant_id}: no retention policy set, skipping")
                continue

            report = retention.apply_retention(
                session,
                organization=organization,
                actor_id="apply_retention.py",
                dry_run=not args.confirm,
            )
            mode = "DRY RUN" if report.dry_run else "PURGED"
            print(
                f"[{mode}] {organization.tenant_id}: "
                f"{len(report.purged_case_ids)} cases, "
                f"{report.purged_objects} objects "
                f"(policy: {organization.retention_days} days)"
            )
            for case_id in report.purged_case_ids:
                print(f"          {case_id}")
            for error in report.errors:
                print(f"  [ERROR] {error}", file=sys.stderr)
                exit_code = 1

    if not args.confirm:
        print("\nNothing was deleted. Re-run with --confirm to purge.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
