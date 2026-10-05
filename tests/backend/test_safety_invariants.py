"""The rules that must never regress.

Each test here maps to a clause in `docs/product/intended_use.md`. A failure
means the backend is capable of something the product boundary forbids, not
merely that a feature broke.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.api.main import app
from hemoscan_backend.db.enums import (
    CaseLifecycle,
    ConsensusStatus,
    ReviewDecision,
    ReviewReasonCode,
    UserRole,
)
from hemoscan_backend.db.models import Case, CaseBundleRevision, HumanReview
from hemoscan_backend.security import Permission, ROLE_PERMISSIONS


class TestConsensusIsImmutable:
    """intended_use.md §10.2: no actor may change the Consensus Engine's colour."""

    def test_no_role_can_write_a_consensus_status(self):
        # The absence of such a permission is the enforcement mechanism, so it
        # is asserted directly rather than inferred from endpoint behaviour.
        permission_values = {item.value for item in Permission}
        forbidden = {
            value
            for value in permission_values
            if "consensus" in value or "status" in value or "threshold" in value
        }
        assert forbidden == set(), (
            "A permission that could mutate model output was introduced: "
            f"{forbidden}"
        )

    def test_no_route_exposes_a_case_status_mutation(self):
        # Scoped to /api/cases on purpose: a task's own workflow status is
        # ordinary bookkeeping, but nothing may write a *case* colour.
        mutating = {"POST", "PUT", "PATCH", "DELETE"}
        offenders = []
        for route in app.routes:
            methods = getattr(route, "methods", set()) or set()
            path = getattr(route, "path", "")
            if not methods & mutating or not path.startswith("/api/cases"):
                continue
            if path.endswith("/status") or path.endswith("/consensus"):
                offenders.append(f"{sorted(methods)} {path}")
        assert offenders == [], f"Case-status mutating routes exist: {offenders}"

    def test_review_does_not_change_the_case_colour(
        self, client, auth_headers, completed_case, session_factory
    ):
        case, analysis, revision = completed_case(ConsensusStatus.RED)
        headers = auth_headers(UserRole.HEMATOLOGIST)

        response = client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=headers,
            json={
                "analysis_id": str(analysis.id),
                # The reviewer disagrees with the model outright.
                "decision": ReviewDecision.NOT_CONFIRMED.value,
                "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
                "comment": "Reviewed all WBC; no blasts identified.",
                "close_case": True,
            },
        )
        assert response.status_code == 201, response.text

        with session_factory() as db:
            stored = db.get(Case, case.id)
            # Rejecting the signal closes the workflow but the Red stands.
            assert stored.consensus_status is ConsensusStatus.RED
            assert stored.lifecycle_status is CaseLifecycle.CLOSED

            bundle = db.get(CaseBundleRevision, revision.id)
            assert bundle.consensus_status is ConsensusStatus.RED
            assert bundle.bundle_content_sha256 == "a" * 64


class TestReviewsAreAppendOnly:
    """intended_use.md §9: reviews accumulate; they are never rewritten."""

    def test_no_update_or_delete_route_for_reviews(self):
        offenders = [
            f"{sorted(getattr(route, 'methods', set()))} {getattr(route, 'path', '')}"
            for route in app.routes
            if "review" in getattr(route, "path", "")
            and (getattr(route, "methods", set()) or set()) & {"PUT", "PATCH", "DELETE"}
        ]
        assert offenders == [], f"Reviews are mutable through: {offenders}"

    def test_second_review_is_appended_not_replaced(
        self, client, auth_headers, completed_case, session_factory
    ):
        case, analysis, _ = completed_case(ConsensusStatus.YELLOW)
        headers = auth_headers(UserRole.HEMATOLOGIST)
        body = {
            "analysis_id": str(analysis.id),
            "decision": ReviewDecision.CONFIRMED_FOR_FURTHER_REVIEW.value,
            "reason_code": ReviewReasonCode.AGREES_WITH_MODEL.value,
            "close_case": False,
        }

        first = client.post(f"/api/cases/{case.case_id}/reviews", headers=headers, json=body)
        second = client.post(f"/api/cases/{case.case_id}/reviews", headers=headers, json=body)
        assert first.status_code == 201 and second.status_code == 201
        assert first.json()["id"] != second.json()["id"]

        with session_factory() as db:
            reviews = db.query(HumanReview).filter(HumanReview.case_pk == case.id).all()
            assert len(reviews) == 2

    def test_review_snapshots_the_evidence_it_addressed(
        self, client, auth_headers, completed_case
    ):
        case, analysis, revision = completed_case(ConsensusStatus.RED)
        headers = auth_headers(UserRole.HEMATOLOGIST)

        response = client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=headers,
            json={
                "analysis_id": str(analysis.id),
                "decision": ReviewDecision.CONFIRMED_FOR_FURTHER_REVIEW.value,
                "reason_code": ReviewReasonCode.AGREES_WITH_MODEL.value,
                "close_case": False,
            },
        )
        payload = response.json()
        # Without this snapshot, a later re-analysis would make a signed
        # review look like it addressed a result it never saw.
        assert payload["consensus_status_at_review"] == ConsensusStatus.RED.value
        assert payload["bundle_content_sha256"] == revision.bundle_content_sha256


class TestRedCaseWorkflow:
    """intended_use.md §8.1: a Red case needs an explicit clinical decision."""

    def test_red_case_cannot_be_closed_with_a_technical_excuse(
        self, client, auth_headers, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        headers = auth_headers(UserRole.HEMATOLOGIST)

        response = client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=headers,
            json={
                "analysis_id": str(analysis.id),
                "decision": ReviewDecision.TECHNICAL_FAILURE.value,
                "reason_code": ReviewReasonCode.OTHER.value,
                "close_case": True,
            },
        )
        assert response.status_code == 422
        assert "explicit decision" in response.json()["detail"]

    def test_lab_technician_cannot_review_at_all(
        self, client, auth_headers, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        headers = auth_headers(UserRole.LAB_TECH, email="tech2@lab.test")

        response = client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=headers,
            json={
                "analysis_id": str(analysis.id),
                "decision": ReviewDecision.NOT_CONFIRMED.value,
                "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
                "close_case": True,
            },
        )
        assert response.status_code == 403

    def test_review_requires_a_completed_analysis(
        self, client, auth_headers, completed_case, session_factory
    ):
        from hemoscan_backend.db.enums import AnalysisState
        from hemoscan_backend.db.models import Analysis

        case, analysis, _ = completed_case(ConsensusStatus.YELLOW)
        with session_factory() as db:
            db.get(Analysis, analysis.id).state = AnalysisState.RUNNING_INFERENCE
            db.commit()

        response = client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=auth_headers(UserRole.HEMATOLOGIST),
            json={
                "analysis_id": str(analysis.id),
                "decision": ReviewDecision.NOT_CONFIRMED.value,
                "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
                "close_case": False,
            },
        )
        assert response.status_code == 409


class TestRoleMatrix:
    """steps.md Этап 4 role table."""

    @pytest.mark.parametrize(
        ("role", "permission", "expected"),
        [
            (UserRole.LAB_TECH, Permission.CASE_CREATE, True),
            (UserRole.LAB_TECH, Permission.REVIEW_SUBMIT, False),
            (UserRole.LAB_TECH, Permission.CASE_READ_ALL, False),
            (UserRole.HEMATOLOGIST, Permission.REVIEW_SUBMIT, True),
            (UserRole.HEMATOLOGIST, Permission.CASE_CLOSE, True),
            (UserRole.LAB_DIRECTOR, Permission.LAB_RADAR_READ, True),
            (UserRole.ML_ENGINEER, Permission.REVIEW_SUBMIT, False),
            (UserRole.ML_ENGINEER, Permission.ARTIFACT_READ, False),
            (UserRole.AUDITOR, Permission.AUDIT_READ, True),
            (UserRole.AUDITOR, Permission.CASE_CREATE, False),
            (UserRole.ADMIN, Permission.USER_MANAGE, True),
            (UserRole.ADMIN, Permission.REVIEW_SUBMIT, False),
            (UserRole.ADMIN, Permission.CASE_CLOSE, False),
        ],
    )
    def test_permission_matrix(self, role, permission, expected):
        assert (permission in ROLE_PERMISSIONS[role]) is expected

    def test_administration_never_grants_clinical_authority(self):
        clinical = {Permission.REVIEW_SUBMIT, Permission.CASE_CLOSE}
        assert not (ROLE_PERMISSIONS[UserRole.ADMIN] & clinical), (
            "Platform administration must not carry the right to sign off a case."
        )

    def test_queue_visibility_matches_case_visibility(self):
        # A role that can see every case colour must also be able to see the
        # alert and task queue those colours produce, or the Command Center
        # shows a status it cannot explain. ML engineers are the deliberate
        # exception: they work with technical metrics, not the clinical queue.
        for role, permissions in ROLE_PERMISSIONS.items():
            if role is UserRole.ML_ENGINEER:
                continue
            if Permission.CASE_READ_ALL in permissions:
                assert Permission.ALERT_READ in permissions, role.value
                assert Permission.TASK_READ in permissions, role.value

    def test_alert_visibility_never_implies_authority(self):
        # Seeing the queue is not the same as being allowed to silence it.
        for role, permissions in ROLE_PERMISSIONS.items():
            if Permission.ALERT_ACKNOWLEDGE in permissions:
                assert Permission.REVIEW_SUBMIT in permissions, (
                    f"Role '{role.value}' can acknowledge an alert without being "
                    "able to record the review that justifies closing it."
                )

    def test_auditor_cannot_write_anything(self):
        writing = {
            Permission.CASE_CREATE,
            Permission.ANALYSIS_RUN,
            Permission.REVIEW_SUBMIT,
            Permission.CASE_CLOSE,
            Permission.USER_MANAGE,
        }
        assert not (ROLE_PERMISSIONS[UserRole.AUDITOR] & writing)


class TestTenantIsolation:
    def test_user_cannot_see_another_organizations_case(
        self, client, auth_headers, completed_case, session_factory, make_user
    ):
        from hemoscan_backend.db.models import Organization

        case, _, _ = completed_case(ConsensusStatus.YELLOW)
        with session_factory() as db:
            other = Organization(tenant_id="LAB-OTHER", display_name="Other Lab")
            db.add(other)
            db.commit()
            db.refresh(other)

        headers = auth_headers(
            UserRole.HEMATOLOGIST, email="outsider@other.test", org=other
        )
        response = client.get(f"/api/cases/{case.case_id}", headers=headers)
        # 404, not 403: an invisible case must be indistinguishable from a
        # nonexistent one, or the API becomes a case-ID oracle.
        assert response.status_code == 404

    def test_lab_technician_sees_only_own_uploads(
        self, client, auth_headers, completed_case, make_user
    ):
        owner = make_user(UserRole.LAB_TECH, email="owner@lab.test")
        completed_case(ConsensusStatus.GREEN, owner=owner)

        other_tech = auth_headers(UserRole.LAB_TECH, email="other-tech@lab.test")
        listing = client.get("/api/cases", headers=other_tech)
        assert listing.status_code == 200
        assert listing.json()["total"] == 0

        hematologist = auth_headers(UserRole.HEMATOLOGIST)
        listing = client.get("/api/cases", headers=hematologist)
        assert listing.json()["total"] == 1


class TestAuthentication:
    def test_unauthenticated_request_is_rejected(self, client):
        assert client.get("/api/cases").status_code == 401

    def test_refresh_token_is_not_accepted_as_access_token(
        self, client, make_user, sign_in
    ):
        user = make_user(UserRole.HEMATOLOGIST, email="refresh@lab.test")
        refresh_token = sign_in(user.email)["tokens"]["refresh_token"]

        # A refresh token used as a bearer credential would silently stretch
        # the access window from minutes to days.
        response = client.get(
            "/api/cases", headers={"Authorization": f"Bearer {refresh_token}"}
        )
        assert response.status_code == 401

    def test_wrong_password_and_unknown_user_answer_identically(
        self, client, make_user
    ):
        user = make_user(UserRole.HEMATOLOGIST, email="known@lab.test")
        wrong = client.post(
            "/api/auth/login", json={"email": user.email, "password": "wrong-password"}
        )
        unknown = client.post(
            "/api/auth/login",
            json={"email": "nobody@lab.test", "password": "wrong-password"},
        )
        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json()["detail"] == unknown.json()["detail"]
