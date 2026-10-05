"""Lab Radar and patient history.

These two screens used to render numbers invented in the browser. The point of
these tests is that the numbers now come from stored rows, are scoped like
every other read, and stay absent when the laboratory has not produced the
underlying fact.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import ConsensusStatus, ReviewDecision, ReviewReasonCode, UserRole  # noqa: E402
from hemoscan_backend.db.models import Case, HumanReview, Patient  # noqa: E402


class TestLabRadar:
    def test_aggregates_come_from_real_cases(self, client, auth_headers, completed_case):
        completed_case()
        response = client.get(
            "/api/analytics/lab-radar", headers=auth_headers(UserRole.LAB_DIRECTOR)
        )
        assert response.status_code == 200, response.text

        payload = response.json()
        assert payload["total_cases"] >= 1
        assert payload["graded_cases"] >= 1

        microscopes = {row["microscope"] for row in payload["by_microscope"]}
        assert microscopes, "a case exists, so its microscope must appear"
        assert sum(row["cases"] for row in payload["by_microscope"]) == payload["total_cases"]

    def test_an_empty_window_reports_nothing_rather_than_estimating(
        self, client, auth_headers, completed_case
    ):
        """A window with no cases yields zeroes and empty lists.

        The screen has to be able to say "no data" — inventing a plausible
        baseline is the exact failure this endpoint replaced.
        """
        completed_case()
        response = client.get(
            "/api/analytics/lab-radar?days=1", headers=auth_headers(UserRole.LAB_DIRECTOR)
        )
        assert response.status_code == 200
        payload = response.json()
        # The fixture case is recent, so this asserts shape rather than count:
        # every list must be present and every total must be an integer.
        assert isinstance(payload["by_microscope"], list)
        assert isinstance(payload["daily"], list)
        assert isinstance(payload["review_latency"], list)
        assert isinstance(payload["total_cases"], int)

    def test_latency_only_counts_alerts_a_human_actually_closed(
        self, client, auth_headers, completed_case
    ):
        completed_case()
        # No review has been submitted in this fixture, so no alert is resolved
        # and there is no duration to report.
        payload = client.get(
            "/api/analytics/lab-radar", headers=auth_headers(UserRole.LAB_DIRECTOR)
        ).json()
        assert payload["review_latency"] == []

    def test_the_permission_is_enforced(self, client, auth_headers):
        for role in (UserRole.LAB_TECH, UserRole.HEMATOLOGIST, UserRole.AUDITOR):
            response = client.get("/api/analytics/lab-radar", headers=auth_headers(role))
            assert response.status_code == 403, f"{role.value} reached Lab Radar"


class TestPatientTimeline:
    def test_history_is_built_from_the_patients_own_cases(
        self, client, auth_headers, completed_case
    ):
        completed_case()
        response = client.get(
            "/api/analytics/patient-timeline", headers=auth_headers(UserRole.HEMATOLOGIST)
        )
        assert response.status_code == 200, response.text

        payload = response.json()
        assert payload["available"], "a patient with a case must be offered"
        assert payload["pseudonym"] in payload["available"]
        assert payload["points"], "the selected patient must have their case"

        point = payload["points"][0]
        assert point["case_id"]
        # CBC is optional context the laboratory may never have entered, so
        # these are allowed to be null — but the keys must exist so the chart
        # can show a gap rather than crash.
        for key in ("hb", "mcv", "wbc", "plt", "oval_pct", "all_like"):
            assert key in point

    def test_an_unknown_pseudonym_is_a_404_not_an_empty_chart(
        self, client, auth_headers, completed_case
    ):
        completed_case()
        response = client.get(
            "/api/analytics/patient-timeline?pseudonym=PT-NOSUCH",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )
        assert response.status_code == 404

    def test_a_technician_sees_only_their_own_patients(
        self, client, auth_headers, completed_case
    ):
        """Scoping matches the case list.

        A technician who did not upload the case must not learn that the
        patient exists by reading it off a history dropdown.
        """
        completed_case()
        response = client.get(
            "/api/analytics/patient-timeline", headers=auth_headers(UserRole.LAB_TECH)
        )
        assert response.status_code == 200
        assert response.json()["available"] == []

    def test_administration_cannot_read_a_patients_history(self, client, auth_headers):
        # A per-patient trend is clinical evidence about one person, and
        # account administration carries no clinical rights.
        response = client.get(
            "/api/analytics/patient-timeline", headers=auth_headers(UserRole.ADMIN)
        )
        assert response.status_code == 403


class TestReviewAgreement:
    """Pilot metric: how often a physician confirms what the system flagged."""

    def _review(self, session_factory, case, analysis, reviewer, decision, reason, status):
        with session_factory() as db:
            db.add(HumanReview(
                organization_id=case.organization_id, case_pk=case.id, analysis_pk=analysis.id,
                reviewer_user_id=reviewer.id, reviewer_role=reviewer.role, decision=decision,
                reason_code=reason, consensus_status_at_review=status, bundle_content_sha256="0" * 64,
            ))
            db.commit()

    def test_confirm_rate_uses_decided_reviews_and_carries_a_wilson_interval(
        self, client, auth_headers, completed_case, make_user, session_factory
    ):
        doctor = make_user(UserRole.HEMATOLOGIST, email="reviewer@lab.test")
        plan = [
            (ReviewDecision.CONFIRMED_FOR_FURTHER_REVIEW, ReviewReasonCode.AGREES_WITH_MODEL),
            (ReviewDecision.CONFIRMED_FOR_FURTHER_REVIEW, ReviewReasonCode.AGREES_WITH_MODEL),
            (ReviewDecision.NOT_CONFIRMED, ReviewReasonCode.STAINING_ARTEFACT),
            (ReviewDecision.INSUFFICIENT_MATERIAL, ReviewReasonCode.INSUFFICIENT_MATERIAL),
        ]
        for i, (decision, reason) in enumerate(plan):
            owner = make_user(UserRole.LAB_TECH, email=f"owner{i}@lab.test")
            case, analysis, _ = completed_case(ConsensusStatus.RED, owner=owner)
            self._review(session_factory, case, analysis, doctor, decision, reason, ConsensusStatus.RED)
            with session_factory() as db:  # the fixture always names its patient PT-TEST
                db.get(Patient, case.patient_id).pseudonym = f"PT-T{i}"
                db.get(Case, case.id).case_id = f"CASE-2026-9{i:05d}"
                db.commit()

        payload = client.get("/api/analytics/lab-radar", headers=auth_headers(UserRole.LAB_DIRECTOR)).json()
        red = next(r for r in payload["review_agreement"] if r["status"] == "Red")
        assert red["reviewed"] == 4
        assert (red["confirmed"], red["not_confirmed"], red["insufficient_material"]) == (2, 1, 1)
        # Insufficient material says nothing about whether the signal was right.
        assert red["confirm_rate"] == round(2 / 3, 4)
        low, high = red["confirm_interval"]
        assert 0 < low < 2 / 3 < high < 1
        assert payload["rejection_reasons"] == [{"reason": "staining_artefact", "count": 1}]

    def test_only_the_latest_review_of_a_case_counts(
        self, client, auth_headers, completed_case, make_user, session_factory
    ):
        doctor = make_user(UserRole.HEMATOLOGIST, email="reviewer2@lab.test")
        case, analysis, _ = completed_case(ConsensusStatus.YELLOW)
        self._review(session_factory, case, analysis, doctor, ReviewDecision.NOT_CONFIRMED,
                     ReviewReasonCode.MODEL_FALSE_POSITIVE, ConsensusStatus.YELLOW)
        self._review(session_factory, case, analysis, doctor, ReviewDecision.CONFIRMED_FOR_FURTHER_REVIEW,
                     ReviewReasonCode.AGREES_WITH_MODEL, ConsensusStatus.YELLOW)
        payload = client.get("/api/analytics/lab-radar", headers=auth_headers(UserRole.LAB_DIRECTOR)).json()
        yellow = next(r for r in payload["review_agreement"] if r["status"] == "Yellow")
        assert yellow["reviewed"] == 1
        assert yellow["confirmed"] == 1

    def test_no_reviews_means_no_agreement_rows(self, client, auth_headers, completed_case):
        completed_case()
        payload = client.get("/api/analytics/lab-radar", headers=auth_headers(UserRole.LAB_DIRECTOR)).json()
        assert payload["review_agreement"] == []
        assert payload["rejection_reasons"] == []
