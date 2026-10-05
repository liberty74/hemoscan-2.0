"""Stage 4: alerts, tasks and the Active Learning queue."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import (
    AlertSeverity,
    AlertStatus,
    ConsensusStatus,
    FeedbackTargetTask,
    FeedbackValidationStatus,
    ReviewDecision,
    ReviewReasonCode,
    TaskPriority,
    TaskStatus,
    TaskType,
    UserRole,
)
from hemoscan_backend.db.models import Alert, FeedbackLabel, Task
from hemoscan_backend.services import workflow

TWIN_REPORT_RED = {
    "fusion": {"decision_quality": "limited", "technical_agreement": "partial"},
    "disagreements": [{"code": "TB_CELL_EXPERT_DISAGREEMENT", "severity": "critical"}],
    "module_consensus": {"leukemia": {"all_like_safety_union_count": 3}},
}

TWIN_REPORT_GREEN = {
    "fusion": {"decision_quality": "full", "technical_agreement": "full"},
    "disagreements": [],
    "module_consensus": {"leukemia": {"all_like_safety_union_count": 0}},
}


class TestAlertGeneration:
    def test_green_raises_no_alert(
        self, session_factory, organization, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.GREEN)
        with session_factory() as db:
            alerts = workflow.raise_alerts_for_analysis(
                db,
                organization_id=organization.id,
                case_pk=case.id,
                case_id=case.case_id,
                analysis_pk=analysis.id,
                consensus=ConsensusStatus.GREEN,
                twin_report=TWIN_REPORT_GREEN,
                actor_id="worker",
            )
            db.commit()
        # Green still needs human interpretation, but not an alarm.
        assert alerts == []

    def test_red_raises_a_critical_alert_and_an_urgent_task(
        self, session_factory, organization, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        with session_factory() as db:
            workflow.raise_alerts_for_analysis(
                db,
                organization_id=organization.id,
                case_pk=case.id,
                case_id=case.case_id,
                analysis_pk=analysis.id,
                consensus=ConsensusStatus.RED,
                twin_report=TWIN_REPORT_RED,
                actor_id="worker",
            )
            db.commit()

            alert = db.query(Alert).filter(Alert.case_pk == case.id).one()
            assert alert.severity is AlertSeverity.CRITICAL
            assert alert.status is AlertStatus.OPEN
            # Claims Matrix: a model signal, never a diagnosis.
            assert "diagnosis" in alert.message.lower()
            assert "leukemia" not in alert.message.lower()

            task = db.query(Task).filter(Task.case_pk == case.id).one()
            assert task.task_type is TaskType.CRITICAL_REVIEW
            assert task.priority is TaskPriority.URGENT
            # Unassigned on purpose: the system does not know who is on shift.
            assert task.assigned_to_user_id is None
            assert task.due_at is not None

    def test_yellow_raises_a_warning(
        self, session_factory, organization, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.YELLOW)
        with session_factory() as db:
            workflow.raise_alerts_for_analysis(
                db,
                organization_id=organization.id,
                case_pk=case.id,
                case_id=case.case_id,
                analysis_pk=analysis.id,
                consensus=ConsensusStatus.YELLOW,
                twin_report=TWIN_REPORT_GREEN,
                actor_id="worker",
            )
            db.commit()
            alert = db.query(Alert).filter(Alert.case_pk == case.id).one()
            task = db.query(Task).filter(Task.case_pk == case.id).one()
        assert alert.severity is AlertSeverity.WARNING
        assert task.task_type is TaskType.MANUAL_REVIEW
        assert task.priority is TaskPriority.NORMAL

    def test_no_api_route_creates_an_alert(self):
        from hemoscan_backend.api.main import app

        offenders = [
            f"{sorted(getattr(route, 'methods', set()))} {getattr(route, 'path', '')}"
            for route in app.routes
            if getattr(route, "path", "") == "/api/alerts"
            and (getattr(route, "methods", set()) or set()) & {"POST", "PUT", "PATCH"}
        ]
        assert offenders == [], f"Alerts can be fabricated through: {offenders}"


class TestAlertLifecycle:
    def _raise(self, session_factory, organization, case, analysis, consensus):
        with session_factory() as db:
            workflow.raise_alerts_for_analysis(
                db,
                organization_id=organization.id,
                case_pk=case.id,
                case_id=case.case_id,
                analysis_pk=analysis.id,
                consensus=consensus,
                twin_report=TWIN_REPORT_RED,
                actor_id="worker",
            )
            db.commit()
            return db.query(Alert).filter(Alert.case_pk == case.id).one().id

    def test_acknowledging_does_not_resolve(
        self, client, auth_headers, session_factory, organization, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        alert_id = self._raise(
            session_factory, organization, case, analysis, ConsensusStatus.RED
        )

        response = client.post(
            f"/api/alerts/{alert_id}/acknowledge",
            headers=auth_headers(UserRole.HEMATOLOGIST),
            json={"note": "Reviewing now."},
        )
        assert response.status_code == 200
        # "Seen" is not "handled": only a submitted review resolves an alert.
        assert response.json()["status"] == AlertStatus.ACKNOWLEDGED.value
        assert response.json()["resolved_at"] is None

    def test_lab_technician_cannot_acknowledge(
        self, client, auth_headers, session_factory, organization, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        alert_id = self._raise(
            session_factory, organization, case, analysis, ConsensusStatus.RED
        )
        response = client.post(
            f"/api/alerts/{alert_id}/acknowledge",
            headers=auth_headers(UserRole.LAB_TECH, email="ack-tech@lab.test"),
            json={},
        )
        assert response.status_code == 403

    def test_review_resolves_the_alert_and_closes_the_task(
        self, client, auth_headers, session_factory, organization, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        self._raise(session_factory, organization, case, analysis, ConsensusStatus.RED)

        response = client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=auth_headers(UserRole.HEMATOLOGIST),
            json={
                "analysis_id": str(analysis.id),
                "decision": ReviewDecision.CONFIRMED_FOR_FURTHER_REVIEW.value,
                "reason_code": ReviewReasonCode.AGREES_WITH_MODEL.value,
                "close_case": True,
            },
        )
        assert response.status_code == 201
        review_id = response.json()["id"]

        with session_factory() as db:
            alert = db.query(Alert).filter(Alert.case_pk == case.id).one()
            task = db.query(Task).filter(Task.case_pk == case.id).one()
        assert alert.status is AlertStatus.RESOLVED
        # An alert can never be closed by an unexplained click.
        assert str(alert.resolving_review_pk) == review_id
        assert task.status is TaskStatus.DONE

    def test_alert_task_cannot_be_ticked_off_directly(
        self, client, auth_headers, session_factory, organization, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        self._raise(session_factory, organization, case, analysis, ConsensusStatus.RED)
        with session_factory() as db:
            task_id = db.query(Task).filter(Task.case_pk == case.id).one().id

        response = client.post(
            f"/api/tasks/{task_id}/status",
            headers=auth_headers(UserRole.HEMATOLOGIST),
            json={"status": TaskStatus.DONE.value},
        )
        # Otherwise a Red case loses its obligation with no clinical record.
        assert response.status_code == 409
        assert "submitting a review" in response.json()["detail"]


class TestTaskBoard:
    def test_claiming_a_task(
        self, client, auth_headers, session_factory, organization, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.YELLOW)
        with session_factory() as db:
            workflow.raise_alerts_for_analysis(
                db,
                organization_id=organization.id,
                case_pk=case.id,
                case_id=case.case_id,
                analysis_pk=analysis.id,
                consensus=ConsensusStatus.YELLOW,
                twin_report=TWIN_REPORT_GREEN,
                actor_id="worker",
            )
            db.commit()
            task_id = db.query(Task).filter(Task.case_pk == case.id).one().id

        headers = auth_headers(UserRole.HEMATOLOGIST)
        claimed = client.post(f"/api/tasks/{task_id}/claim", headers=headers)
        assert claimed.status_code == 200
        assert claimed.json()["status"] == TaskStatus.IN_PROGRESS.value

        other = auth_headers(UserRole.LAB_DIRECTOR, email="director@lab.test")
        conflict = client.post(f"/api/tasks/{task_id}/claim", headers=other)
        assert conflict.status_code == 409


class TestActiveLearningQueue:
    def _submit_with_corrections(self, client, headers, case, analysis):
        return client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=headers,
            json={
                "analysis_id": str(analysis.id),
                "decision": ReviewDecision.NOT_CONFIRMED.value,
                "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
                "close_case": False,
                "cell_corrections": [
                    {
                        "cell_id": "CELL-0001",
                        "target_task": FeedbackTargetTask.DETECTOR.value,
                        "reason_code": ReviewReasonCode.DETECTOR_FALSE_OBJECT.value,
                        "corrected_class": "not_object",
                        "comment": "Stain artefact, not a cell.",
                    },
                    {
                        "cell_id": "CELL-0002",
                        "target_task": FeedbackTargetTask.WBC_FORMULA.value,
                        "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
                        "corrected_class": "Lymphocyte",
                    },
                ],
            },
        )

    def test_corrections_are_captured_as_pending_labels(
        self, client, auth_headers, completed_case, session_factory
    ):
        case, analysis, revision = completed_case(ConsensusStatus.RED)
        response = self._submit_with_corrections(
            client, auth_headers(UserRole.HEMATOLOGIST), case, analysis
        )
        assert response.status_code == 201

        with session_factory() as db:
            labels = db.query(FeedbackLabel).filter(FeedbackLabel.case_pk == case.id).all()
        assert len(labels) == 2
        for label in labels:
            # Nothing reaches a training set on one clinician's click.
            assert label.validation_status is FeedbackValidationStatus.PENDING_VALIDATION
            assert label.bundle_content_sha256 == revision.bundle_content_sha256

    def test_reviewer_cannot_validate_their_own_correction(
        self, client, make_user, sign_in, completed_case, session_factory
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        doctor = make_user(UserRole.HEMATOLOGIST, email="selfvalidate@lab.test")
        headers = {
            "Authorization": f"Bearer {sign_in(doctor.email)['tokens']['access_token']}"
        }
        self._submit_with_corrections(client, headers, case, analysis)

        with session_factory() as db:
            label_id = db.query(FeedbackLabel).first().id

        response = client.post(
            f"/api/feedback/{label_id}/validate",
            headers=headers,
            json={"validation_status": FeedbackValidationStatus.ACCEPTED.value},
        )
        assert response.status_code == 403
        assert "different specialist" in response.json()["detail"]

    def test_export_returns_only_accepted_labels(
        self, client, auth_headers, make_user, sign_in, completed_case, session_factory
    ):
        case, analysis, _ = completed_case(ConsensusStatus.RED)
        doctor = make_user(UserRole.HEMATOLOGIST, email="corrector@lab.test")
        doctor_headers = {
            "Authorization": f"Bearer {sign_in(doctor.email)['tokens']['access_token']}"
        }
        self._submit_with_corrections(client, doctor_headers, case, analysis)

        with session_factory() as db:
            label_ids = [row.id for row in db.query(FeedbackLabel).all()]

        senior_headers = auth_headers(UserRole.LAB_DIRECTOR, email="senior@lab.test")
        accepted = client.post(
            f"/api/feedback/{label_ids[0]}/validate",
            headers=senior_headers,
            json={"validation_status": FeedbackValidationStatus.ACCEPTED.value},
        )
        assert accepted.status_code == 200
        client.post(
            f"/api/feedback/{label_ids[1]}/validate",
            headers=senior_headers,
            json={
                "validation_status": FeedbackValidationStatus.REJECTED.value,
                "note": "Not suitable for the target task.",
            },
        )

        export = client.get("/api/feedback/export", headers=senior_headers)
        assert export.status_code == 200
        payload = export.json()
        assert payload["accepted_label_count"] == 1
        # The export must not read as "ready to train on".
        assert "not a training set" in payload["warning"]

    def test_ml_engineer_can_export_but_not_validate(self):
        from hemoscan_backend.security import Permission, ROLE_PERMISSIONS

        permissions = ROLE_PERMISSIONS[UserRole.ML_ENGINEER]
        assert Permission.FEEDBACK_EXPORT in permissions
        assert Permission.FEEDBACK_VALIDATE not in permissions
