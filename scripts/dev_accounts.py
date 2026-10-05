"""Create one local account per role, and reset MFA when it is in the way.

For local work the login screen offers a button per role, and each button has
to land on an account that actually exists — otherwise "log in as auditor"
fails with a password error and the role is unreachable.

    python scripts\\dev_accounts.py                 # create anything missing
    python scripts\\dev_accounts.py --reset-mfa     # also clear every enrolment

`--reset-mfa` exists because a TOTP secret is shown exactly once. Lose it and
the account is locked out for good: the server keeps only the secret, never a
way to redisplay it. Clearing the enrolment sends the next login back to the
QR screen. It is a local development command and there is deliberately no API
route that does this — such a route would be an MFA bypass.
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

from hemoscan_backend.config import get_settings  # noqa: E402
from hemoscan_backend.db.base import SessionLocal  # noqa: E402
from hemoscan_backend.db.enums import UserRole  # noqa: E402
from hemoscan_backend.db.models import Organization, User  # noqa: E402
from hemoscan_backend.security import hash_password  # noqa: E402

DEFAULT_PASSWORD = "HemoScan2026!Lab"

# The login screen derives the email from the role name, so these must stay in
# lockstep with ROLES in frontend/src/pages/Login.tsx.
FULL_NAMES: dict[UserRole, str] = {
    UserRole.LAB_TECH: "Лаборант (демо)",
    UserRole.HEMATOLOGIST: "Врач-гематолог (демо)",
    UserRole.LAB_DIRECTOR: "Заведующий лабораторией (демо)",
    UserRole.ML_ENGINEER: "ML-инженер (демо)",
    UserRole.ADMIN: "Администратор (демо)",
    UserRole.AUDITOR: "Аудитор (демо)",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Local per-role accounts.")
    parser.add_argument("--tenant-id", default=settings.default_tenant)
    parser.add_argument("--password", default=DEFAULT_PASSWORD)
    parser.add_argument(
        "--reset-mfa",
        action="store_true",
        help="Clear every enrolment so the next login shows the QR again.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    password_hash = hash_password(args.password)

    with SessionLocal() as session:
        organization = session.execute(
            select(Organization).where(Organization.tenant_id == args.tenant_id)
        ).scalar_one_or_none()
        if organization is None:
            print(
                f"[FAIL] No organization for tenant {args.tenant_id!r}. "
                "Run scripts/bootstrap_backend.py first.",
                file=sys.stderr,
            )
            return 1

        for role in UserRole:
            email = f"{role.value}@hemoscan.local"
            user = session.execute(
                select(User).where(
                    User.organization_id == organization.id, User.email == email
                )
            ).scalar_one_or_none()

            if user is None:
                session.add(
                    User(
                        organization_id=organization.id,
                        email=email,
                        full_name=FULL_NAMES[role],
                        password_hash=password_hash,
                        role=role,
                    )
                )
                print(f"[NEW]  {email:32} {role.value}")
            else:
                # Keep the password in step with what the login screen fills in,
                # so a stale hash cannot lock the role out.
                user.password_hash = password_hash
                print(f"[SAME] {email:32} {role.value}")

        if args.reset_mfa:
            print()
            for user in session.execute(select(User)).scalars():
                if not user.mfa_enabled and user.mfa_secret is None:
                    continue
                user.mfa_enabled = False
                user.mfa_secret = None
                user.mfa_recovery_hashes = None
                user.mfa_last_counter = None
                print(f"[MFA]  reset {user.email}")

        session.commit()

    print(f"\nPassword for every account above: {args.password}")
    print("Roles that require MFA will show the QR screen on next login.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
