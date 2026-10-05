"""Create the first organization and administrator.

Run once after `alembic upgrade head`:

    python scripts\\bootstrap_backend.py --email admin@lab.local --password "..."

Creating the first admin through an API endpoint would mean shipping an
unauthenticated user-creation route, so it is deliberately a local command.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sqlalchemy import select  # noqa: E402

from hemoscan_backend.config import get_settings  # noqa: E402
from hemoscan_backend.db.base import SessionLocal  # noqa: E402
from hemoscan_backend.db.enums import UserRole  # noqa: E402
from hemoscan_backend.db.models import Organization, User  # noqa: E402
from hemoscan_backend.security import WeakPasswordError, hash_password  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Bootstrap the HemoScan backend.")
    parser.add_argument("--tenant-id", default=settings.default_tenant)
    parser.add_argument("--organization-name", default="HemoScan Research Laboratory")
    parser.add_argument("--email", required=True)
    parser.add_argument("--full-name", default="Platform Administrator")
    parser.add_argument(
        "--password",
        default=None,
        help="Omit to be prompted, which keeps the password out of shell history.",
    )
    parser.add_argument(
        "--role",
        default=UserRole.ADMIN.value,
        choices=[role.value for role in UserRole],
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    password = args.password or getpass.getpass("Password: ")

    try:
        password_hash = hash_password(password)
    except WeakPasswordError as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1

    email = args.email.strip().lower()

    with SessionLocal() as session:
        organization = session.execute(
            select(Organization).where(Organization.tenant_id == args.tenant_id)
        ).scalar_one_or_none()
        if organization is None:
            organization = Organization(
                tenant_id=args.tenant_id,
                display_name=args.organization_name,
            )
            session.add(organization)
            session.flush()
            print(f"[OK] Organization created: {organization.tenant_id}")
        else:
            print(f"[..] Organization already exists: {organization.tenant_id}")

        existing = session.execute(
            select(User).where(
                User.organization_id == organization.id, User.email == email
            )
        ).scalar_one_or_none()
        if existing is not None:
            print(f"[FAIL] User {email} already exists.", file=sys.stderr)
            return 1

        user = User(
            organization_id=organization.id,
            email=email,
            full_name=args.full_name,
            password_hash=password_hash,
            role=UserRole(args.role),
        )
        session.add(user)
        session.commit()

    print(f"[OK] User created: {email} ({args.role})")
    print("Obtain a token:  POST /api/auth/login")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
