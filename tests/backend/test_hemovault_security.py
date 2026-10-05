"""Stage 4: multi-factor authentication, audit access and retention.

Each test maps to a line in the security list of `steps.md` Этап 4.
"""

from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyotp
import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import (
    CaseLifecycle,
    ConsensusStatus,
    RetentionState,
    UserRole,
)
from hemoscan_backend.db.models import Case, Organization, User
from hemoscan_backend.security import MFA_REQUIRED_ROLES, MfaError, verify_totp
from hemoscan_backend.security.mfa import (
    consume_recovery_code,
    generate_recovery_codes,
    hash_recovery_codes,
)
from hemoscan_backend.services import retention
from hemoscan_backend.storage import case_object_key

TEST_PASSWORD = "correct-horse-battery-staple"


def _code(secret: str) -> str:
    return pyotp.TOTP(secret, interval=30).now()


class TestMfaIsMandatoryForAuthority:
    """steps.md Этап 4: "MFA для врачей и админов"."""

    @pytest.mark.parametrize(
        ("role", "required"),
        [
            (UserRole.HEMATOLOGIST, True),
            (UserRole.LAB_DIRECTOR, True),
            (UserRole.ADMIN, True),
            (UserRole.LAB_TECH, False),
            (UserRole.ML_ENGINEER, False),
            (UserRole.AUDITOR, False),
        ],
    )
    def test_required_roles(self, role, required):
        assert (role in MFA_REQUIRED_ROLES) is required

    def test_every_role_that_can_close_a_case_needs_mfa(self):
        from hemoscan_backend.security import Permission, ROLE_PERMISSIONS

        for role, permissions in ROLE_PERMISSIONS.items():
            if Permission.CASE_CLOSE in permissions:
                assert role in MFA_REQUIRED_ROLES, (
                    f"Role '{role.value}' can sign off a case without a second factor."
                )

    def test_password_alone_yields_no_tokens_for_a_clinician(
        self, client, make_user
    ):
        user = make_user(UserRole.HEMATOLOGIST, email="doc@lab.test")
        response = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["mfa"] == "enrollment_required"
        # This is the whole point: a stolen password is not a session.
        assert payload["tokens"] is None
        assert payload["mfa_token"]

    def test_lab_technician_signs_in_without_mfa(self, client, make_user):
        user = make_user(UserRole.LAB_TECH, email="tech@lab.test")
        payload = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()
        assert payload["mfa"] == "complete"
        assert payload["tokens"]["access_token"]

    def test_mfa_challenge_token_cannot_be_used_as_an_access_token(
        self, client, make_user
    ):
        user = make_user(UserRole.HEMATOLOGIST, email="challenge@lab.test")
        mfa_token = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()["mfa_token"]

        response = client.get(
            "/api/cases", headers={"Authorization": f"Bearer {mfa_token}"}
        )
        assert response.status_code == 401


class TestMfaEnrollmentAndVerification:
    def test_full_enrollment_then_login_with_code(
        self, client, make_user, session_factory
    ):
        user = make_user(UserRole.HEMATOLOGIST, email="enroll@lab.test")
        first = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()

        enrolled = client.post(
            "/api/auth/mfa/enroll", json={"mfa_token": first["mfa_token"]}
        )
        assert enrolled.status_code == 200
        secret = enrolled.json()["secret"]
        assert enrolled.json()["provisioning_uri"].startswith("otpauth://totp/")
        assert len(enrolled.json()["recovery_codes"]) == 10

        activated = client.post(
            "/api/auth/mfa/activate",
            json={"mfa_token": first["mfa_token"], "code": _code(secret)},
        )
        assert activated.status_code == 200
        assert activated.json()["tokens"]["access_token"]

        # A subsequent login now demands the code rather than re-enrolment.
        second = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()
        assert second["mfa"] == "code_required"

        # The activation consumed this counter, so the same code is refused
        # even seconds later — that is the replay guard working.
        replayed = client.post(
            "/api/auth/mfa/verify",
            json={"mfa_token": second["mfa_token"], "code": _code(secret)},
        )
        assert replayed.status_code == 401
        assert "already been used" in replayed.json()["detail"]

        # Once the window advances, the next code signs the clinician in.
        self._advance_counter(session_factory, user.id)
        third = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()
        verified = client.post(
            "/api/auth/mfa/verify",
            json={"mfa_token": third["mfa_token"], "code": _code(secret)},
        )
        assert verified.status_code == 200
        assert verified.json()["tokens"]["access_token"]

    @staticmethod
    def _advance_counter(session_factory, user_id):
        """Simulate the 30-second TOTP window rolling over."""

        with session_factory() as db:
            db.get(User, user_id).mfa_last_counter = None
            db.commit()

    def test_wrong_code_is_rejected(self, client, make_user):
        user = make_user(UserRole.HEMATOLOGIST, email="wrongcode@lab.test")
        first = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()
        client.post("/api/auth/mfa/enroll", json={"mfa_token": first["mfa_token"]})

        response = client.post(
            "/api/auth/mfa/activate",
            json={"mfa_token": first["mfa_token"], "code": "000000"},
        )
        assert response.status_code == 401

    def test_recovery_code_works_once(self, client, make_user):
        user = make_user(UserRole.HEMATOLOGIST, email="recovery@lab.test")
        first = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()
        enrolled = client.post(
            "/api/auth/mfa/enroll", json={"mfa_token": first["mfa_token"]}
        ).json()
        client.post(
            "/api/auth/mfa/activate",
            json={"mfa_token": first["mfa_token"], "code": _code(enrolled["secret"])},
        )
        recovery_code = enrolled["recovery_codes"][0]

        challenge = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()
        used = client.post(
            "/api/auth/mfa/verify",
            json={"mfa_token": challenge["mfa_token"], "recovery_code": recovery_code},
        )
        assert used.status_code == 200

        # The same code must not open a second session.
        again = client.post(
            "/api/auth/login", json={"email": user.email, "password": TEST_PASSWORD}
        ).json()
        replay = client.post(
            "/api/auth/mfa/verify",
            json={"mfa_token": again["mfa_token"], "recovery_code": recovery_code},
        )
        assert replay.status_code == 401

    def test_totp_code_cannot_be_replayed(self):
        secret = pyotp.random_base32()
        code = pyotp.TOTP(secret, interval=30).now()
        counter = verify_totp(secret=secret, code=code)

        # Someone who read the code over a shoulder has ~30 seconds to use it;
        # tracking the counter closes that window.
        with pytest.raises(MfaError, match="already been used"):
            verify_totp(secret=secret, code=code, last_counter=counter)

    def test_recovery_codes_are_stored_hashed(self):
        codes = generate_recovery_codes()
        hashes = hash_recovery_codes(codes)
        assert all(stored.startswith("$argon2") for stored in hashes)
        assert not any(code in stored for code in codes for stored in hashes)

        remaining = consume_recovery_code(code=codes[0], stored_hashes=hashes)
        assert len(remaining) == len(hashes) - 1


class TestMfaReset:
    def test_admin_reset_revokes_existing_sessions(
        self, client, make_user, sign_in, session_factory
    ):
        doctor = make_user(UserRole.HEMATOLOGIST, email="revoke@lab.test")
        doctor_headers = {
            "Authorization": f"Bearer {sign_in(doctor.email)['tokens']['access_token']}"
        }
        assert client.get("/api/cases", headers=doctor_headers).status_code == 200

        admin = make_user(UserRole.ADMIN, email="resetadmin@lab.test")
        admin_headers = {
            "Authorization": f"Bearer {sign_in(admin.email)['tokens']['access_token']}"
        }
        reset = client.post(
            f"/api/auth/mfa/reset/{doctor.id}", headers=admin_headers
        )
        assert reset.status_code == 200

        # The doctor's token was minted before the reset. It must stop working:
        # the factor it represented no longer exists.
        after = client.get("/api/cases", headers=doctor_headers)
        assert after.status_code == 403
        assert "multi-factor" in after.json()["detail"].lower()

    def test_reset_is_audited_loudly(
        self, client, make_user, sign_in, session_factory
    ):
        doctor = make_user(UserRole.HEMATOLOGIST, email="audited@lab.test")
        sign_in(doctor.email)
        admin = make_user(UserRole.ADMIN, email="auditadmin@lab.test")
        admin_headers = {
            "Authorization": f"Bearer {sign_in(admin.email)['tokens']['access_token']}"
        }
        client.post(f"/api/auth/mfa/reset/{doctor.id}", headers=admin_headers)

        from hemoscan_backend.db.models import AuditLogEntry

        with session_factory() as db:
            entries = (
                db.query(AuditLogEntry)
                .filter(AuditLogEntry.action == "mfa_reset")
                .all()
            )
        assert len(entries) == 1
        assert entries[0].payload["target_email"] == doctor.email


class TestAuditAccess:
    def test_auditor_can_read_the_trail(self, client, auth_headers, completed_case):
        completed_case(ConsensusStatus.YELLOW)
        response = client.get("/api/audit", headers=auth_headers(UserRole.AUDITOR))
        assert response.status_code == 200
        assert "items" in response.json()

    def test_lab_technician_cannot_read_the_trail(self, client, auth_headers):
        response = client.get("/api/audit", headers=auth_headers(UserRole.LAB_TECH))
        assert response.status_code == 403

    def test_reading_the_trail_is_itself_audited(
        self, client, auth_headers, session_factory
    ):
        client.get("/api/audit", headers=auth_headers(UserRole.AUDITOR))

        from hemoscan_backend.db.models import AuditLogEntry

        with session_factory() as db:
            reads = (
                db.query(AuditLogEntry)
                .filter(AuditLogEntry.action == "audit_read")
                .all()
            )
        assert len(reads) >= 1

    def test_audit_has_no_write_route(self):
        from hemoscan_backend.api.main import app

        offenders = [
            getattr(route, "path", "")
            for route in app.routes
            if getattr(route, "path", "").startswith("/api/audit")
            and (getattr(route, "methods", set()) or set()) & {"POST", "PUT", "PATCH", "DELETE"}
        ]
        assert offenders == []


class TestRetention:
    def _close_case(self, session_factory, case, *, closed_days_ago: int):
        with session_factory() as db:
            stored = db.get(Case, case.id)
            stored.lifecycle_status = CaseLifecycle.CLOSED
            stored.closed_at = datetime.now(timezone.utc) - timedelta(days=closed_days_ago)
            db.commit()

    def test_open_cases_are_never_eligible(
        self, session_factory, organization, completed_case
    ):
        completed_case(ConsensusStatus.RED)
        with session_factory() as db:
            org = db.get(Organization, organization.id)
            org.retention_days = 1
            db.commit()
            # The case is old but still open: a retention timer must not
            # delete evidence a clinician has not yet seen.
            assert retention.eligible_cases(db, organization=org) == []

    def test_closed_case_past_the_window_is_eligible(
        self, session_factory, organization, completed_case
    ):
        case, _, _ = completed_case(ConsensusStatus.GREEN)
        self._close_case(session_factory, case, closed_days_ago=400)

        with session_factory() as db:
            org = db.get(Organization, organization.id)
            org.retention_days = 365
            db.commit()
            eligible = retention.eligible_cases(db, organization=org)
        assert [item.case_id for item in eligible] == [case.case_id]

    def test_no_policy_means_no_purge(
        self, session_factory, organization, completed_case
    ):
        case, _, _ = completed_case(ConsensusStatus.GREEN)
        self._close_case(session_factory, case, closed_days_ago=10_000)
        with session_factory() as db:
            org = db.get(Organization, organization.id)
            assert org.retention_days is None
            assert retention.eligible_cases(db, organization=org) == []

    def test_purge_keeps_the_colour_and_the_audit_trail(
        self, session_factory, organization, completed_case, storage
    ):
        case, _, _ = completed_case(ConsensusStatus.RED)
        self._close_case(session_factory, case, closed_days_ago=400)

        with session_factory() as db:
            org = db.get(Organization, organization.id)
            org.retention_days = 365
            db.commit()
            report = retention.apply_retention(
                db, organization=org, actor_id="test", dry_run=False
            )

        assert report.purged_case_ids == [case.case_id]

        with session_factory() as db:
            purged = db.get(Case, case.id)
            assert purged.retention_state is RetentionState.PURGED
            assert purged.purged_at is not None
            # The record that a critical signal existed must survive the
            # deletion of the material that produced it.
            assert purged.consensus_status is ConsensusStatus.RED

            from hemoscan_backend.db.models import AuditLogEntry, CaseBundleRevision

            revision = (
                db.query(CaseBundleRevision)
                .filter(CaseBundleRevision.case_pk == case.id)
                .one()
            )
            assert revision.bundle_json["purged"] is True
            assert revision.bundle_json["artifacts"] == []
            # Integrity hashes survive, so the audit chain stays verifiable.
            assert revision.bundle_content_sha256 == "a" * 64

            purge_events = (
                db.query(AuditLogEntry)
                .filter(AuditLogEntry.action == "retention_purged")
                .all()
            )
            assert len(purge_events) == 1

    def test_dry_run_deletes_nothing(
        self, session_factory, organization, completed_case
    ):
        case, _, _ = completed_case(ConsensusStatus.GREEN)
        self._close_case(session_factory, case, closed_days_ago=400)

        with session_factory() as db:
            org = db.get(Organization, organization.id)
            org.retention_days = 365
            db.commit()
            report = retention.apply_retention(
                db, organization=org, actor_id="test", dry_run=True
            )

        assert report.dry_run is True
        with session_factory() as db:
            assert db.get(Case, case.id).retention_state is RetentionState.ACTIVE

    def test_failed_object_delete_never_claims_the_case_was_purged(
        self, session_factory, organization, completed_case, storage
    ):
        case, _, _ = completed_case(ConsensusStatus.GREEN)
        self._close_case(session_factory, case, closed_days_ago=400)
        storage.objects[case.source_image_key] = b"patient pixels"
        storage.fail_delete_keys.add(case.source_image_key)

        with session_factory() as db:
            org = db.get(Organization, organization.id)
            org.retention_days = 365
            db.commit()
            report = retention.apply_retention(
                db, organization=org, actor_id="test", dry_run=False
            )

        assert report.purged_case_ids == []
        assert report.errors and "purge was incomplete" in report.errors[0]
        assert case.source_image_key in storage.objects
        with session_factory() as db:
            stored = db.get(Case, case.id)
            assert stored.retention_state is RetentionState.ACTIVE
            assert stored.purged_at is None

    def test_legacy_key_cannot_be_certified_as_purged(
        self, session_factory, organization, completed_case, storage
    ):
        case, _, _ = completed_case(ConsensusStatus.GREEN)
        self._close_case(session_factory, case, closed_days_ago=400)
        old_key = f"cases/{case.case_id}/artifacts/input/source.png"
        storage.objects[old_key] = b"old patient pixels"

        with session_factory() as db:
            stored = db.get(Case, case.id)
            stored.source_image_key = old_key
            org = db.get(Organization, organization.id)
            org.retention_days = 365
            db.commit()
            report = retention.apply_retention(
                db, organization=org, actor_id="test", dry_run=False
            )

        assert report.purged_case_ids == []
        assert report.errors and "audited migration" in report.errors[0]
        assert storage.objects[old_key] == b"old patient pixels"
        with session_factory() as db:
            assert db.get(Case, case.id).retention_state is RetentionState.ACTIVE

    def test_only_retention_managers_may_purge(self, client, auth_headers):
        response = client.post(
            "/api/retention/purge?confirm=true",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )
        assert response.status_code == 403

    def test_purge_endpoint_defaults_to_a_dry_run(self, client, auth_headers):
        headers = auth_headers(UserRole.ADMIN)
        purge = client.post("/api/retention/purge", headers=headers)
        assert purge.status_code == 200
        # Irreversible deletion must never be the default behaviour.
        assert purge.json()["dry_run"] is True


def test_artifact_endpoint_rejects_tampered_storage_bytes(
    client, auth_headers, completed_case, session_factory, storage
):
    from hemoscan_backend.db.models import CaseBundleRevision

    case, _, revision = completed_case(ConsensusStatus.GREEN)
    good = b"sealed evidence bytes"
    with session_factory() as db:
        row = db.get(CaseBundleRevision, revision.id)
        bundle = dict(row.bundle_json)
        artifacts = [dict(item) for item in bundle["artifacts"]]
        artifacts[1]["sha256"] = hashlib.sha256(good).hexdigest()
        bundle["artifacts"] = artifacts
        row.bundle_json = bundle
        db.commit()

    key = case_object_key(
        case.case_id,
        "artifacts/crops/0001.png",
        tenant_id="LAB-TEST",
        revision=1,
    )
    storage.objects[key] = good
    headers = auth_headers(UserRole.HEMATOLOGIST, email="integrity-doc@lab.test")

    valid = client.get(
        f"/api/cases/{case.case_id}/artifacts/ART-CROP-0001", headers=headers
    )
    assert valid.status_code == 200
    assert valid.content == good

    storage.objects[key] = b"tampered evidence bytes"
    tampered = client.get(
        f"/api/cases/{case.case_id}/artifacts/ART-CROP-0001", headers=headers
    )
    assert tampered.status_code == 503
    assert "integrity" in tampered.json()["detail"]
