"""Operations panel: figures come from analysis rows, scoped to the caller's laboratory."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select  # noqa: E402

from hemoscan_backend.db.enums import AnalysisState, UserRole  # noqa: E402
from hemoscan_backend.db.models import Analysis, Case, Organization  # noqa: E402


def _add_runs(session_factory, case_id: str = "CASE-2026-000001") -> None:
    now = datetime.now(timezone.utc)
    with session_factory() as db:
        case = db.execute(select(Case).where(Case.case_id == case_id)).scalar_one()

        def run(state, *, created, started=None, finished=None, error=None, attempts=1):
            db.add(Analysis(
                organization_id=case.organization_id, case_pk=case.id,
                requested_by_user_id=case.created_by_user_id, state=state,
                created_at=now - created, started_at=now - started if started else None,
                finished_at=now - finished if finished else None, error_message=error, attempts=attempts,
            ))

        # two finished runs: 60 s and 120 s of work after 10 s and 30 s in the queue
        run(AnalysisState.COMPLETED, created=timedelta(minutes=20), started=timedelta(minutes=20) - timedelta(seconds=10),
            finished=timedelta(minutes=20) - timedelta(seconds=70))
        run(AnalysisState.COMPLETED, created=timedelta(hours=2), started=timedelta(hours=2) - timedelta(seconds=30),
            finished=timedelta(hours=2) - timedelta(seconds=150))
        run(AnalysisState.FAILED, created=timedelta(hours=1), started=timedelta(minutes=59),
            finished=timedelta(minutes=58), error="worker crashed: " + "x" * 1000, attempts=3)
        # outside the 24 h window
        run(AnalysisState.FAILED, created=timedelta(days=3), started=timedelta(days=3), finished=timedelta(days=3))
        # a run working for 45 minutes and one waiting in the queue for 40
        run(AnalysisState.RUNNING_INFERENCE, created=timedelta(minutes=50), started=timedelta(minutes=45))
        run(AnalysisState.QUEUED, created=timedelta(minutes=40))
        db.commit()


def test_figures_come_from_the_rows(client, auth_headers, completed_case, session_factory):
    completed_case()
    _add_runs(session_factory)
    response = client.get("/api/ops/metrics", headers=auth_headers(UserRole.ADMIN))
    assert response.status_code == 200, response.text
    body = response.json()

    # the fixture's own analysis is completed "now" without a start time
    assert body["completed_in_window"] == 3
    assert body["failed_in_window"] == 1
    assert body["failure_rate"] == 0.25
    assert body["run_time"] == {"count": 2, "median_seconds": 60.0, "p95_seconds": 120.0, "max_seconds": 120.0}
    assert body["queue_wait"]["max_seconds"] == 30.0
    assert body["stuck_running"] == 1
    assert body["queued_over_30_min"] == 1
    assert body["analyses_by_state"]["failed"] == 2
    failure = body["recent_failures"][0]
    assert failure["case_id"] == "CASE-2026-000001" and failure["attempts"] == 3
    assert len(failure["error"]) == 300
    assert body["disk"]["total_gb"] > 0 and 0 <= body["disk"]["free_fraction"] <= 1


def test_another_laboratory_is_not_counted(client, auth_headers, completed_case, session_factory, make_user):
    completed_case()
    _add_runs(session_factory)
    with session_factory() as db:
        other = Organization(tenant_id="LAB-OTHER", display_name="Other Laboratory")
        db.add(other)
        db.commit()
        db.refresh(other)
    headers = auth_headers(UserRole.ADMIN, email="admin@other.test", org=other)
    body = client.get("/api/ops/metrics", headers=headers).json()
    assert body["completed_in_window"] == 0 and body["failed_in_window"] == 0
    assert body["failure_rate"] is None and body["recent_failures"] == []


def test_clinical_roles_without_the_right_are_refused(client, auth_headers):
    for role in (UserRole.LAB_TECH, UserRole.HEMATOLOGIST, UserRole.AUDITOR):
        response = client.get("/api/ops/metrics", headers=auth_headers(role, email=f"{role.value}@x.test"))
        assert response.status_code == 403, role


def test_the_window_is_bounded(client, auth_headers):
    headers = auth_headers(UserRole.ML_ENGINEER)
    assert client.get("/api/ops/metrics?hours=0", headers=headers).status_code == 422
    assert client.get("/api/ops/metrics?hours=169", headers=headers).status_code == 422
    assert client.get("/api/ops/metrics?hours=168", headers=headers).status_code == 200
