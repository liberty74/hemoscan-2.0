"""The user administration screen: listing, scoping and permission."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import UserRole  # noqa: E402
from hemoscan_backend.db.models import Organization  # noqa: E402


class TestListUsers:
    def test_admin_sees_the_organization_roster(self, client, auth_headers, make_user):
        headers = auth_headers(UserRole.ADMIN)
        make_user(UserRole.HEMATOLOGIST, email="doctor@lab.test")
        make_user(UserRole.AUDITOR, email="auditor@lab.test")

        response = client.get("/api/auth/users", headers=headers)
        assert response.status_code == 200, response.text

        emails = {user["email"] for user in response.json()}
        assert {"doctor@lab.test", "auditor@lab.test"} <= emails

    def test_another_tenants_staff_are_not_listed(
        self, client, auth_headers, make_user, session_factory
    ):
        """Multi-tenancy holds on the roster too.

        One deployment can host several laboratories; an administrator of one
        must not be able to enumerate the staff of another.
        """
        with session_factory() as db:
            other = Organization(tenant_id="LAB-OTHER", display_name="Other Laboratory")
            db.add(other)
            db.commit()
            db.refresh(other)

        make_user(UserRole.HEMATOLOGIST, email="outsider@other.test", org=other)
        headers = auth_headers(UserRole.ADMIN)

        response = client.get("/api/auth/users", headers=headers)
        assert response.status_code == 200
        emails = {user["email"] for user in response.json()}
        assert "outsider@other.test" not in emails

    def test_a_clinical_role_cannot_read_the_roster(self, client, auth_headers):
        # Account administration is not a clinical privilege: signing off a Red
        # case and managing accounts are deliberately separate powers.
        for role in (UserRole.HEMATOLOGIST, UserRole.LAB_TECH, UserRole.LAB_DIRECTOR):
            response = client.get("/api/auth/users", headers=auth_headers(role))
            assert response.status_code == 403, f"{role.value} could list users"

    def test_the_roster_never_exposes_secrets(self, client, auth_headers, make_user):
        """Whatever the screen renders must not carry credentials.

        The roster is the one place that returns every account at once, so a
        leaked hash or TOTP secret here would leak the whole laboratory.
        """
        make_user(UserRole.HEMATOLOGIST, email="doctor@lab.test")
        response = client.get("/api/auth/users", headers=auth_headers(UserRole.ADMIN))

        for user in response.json():
            assert "password_hash" not in user
            assert "mfa_secret" not in user
            assert "mfa_recovery_hashes" not in user
