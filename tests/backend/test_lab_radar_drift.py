"""Lab Radar drift alarm (plan §11): last week against the four before it,
per microscope and operator, without crying wolf on small samples."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import (  # noqa: E402
    AnalysisState,
    CaseLifecycle,
    ConsensusStatus,
    UserRole,
)
from hemoscan_backend.db.models import Analysis, Case, Patient  # noqa: E402
from hemoscan_backend.services import drift  # noqa: E402

NOW = datetime(2026, 10, 5, 12, 0, tzinfo=timezone.utc)


def _facts(n, *, days_ago, no_result=0, microscope="MIC-01", operator="Оператор А", discordant=0):
    return [
        drift.CaseFacts(
            created_at=NOW - timedelta(days=days_ago, hours=i % 20),
            microscope=microscope,
            operator=operator,
            no_result=i < no_result,
            discordant=i < discordant,
            unreadable=False,
        )
        for i in range(n)
    ]


class TestDetector:
    def test_a_jump_in_failed_cases_raises_an_alarm(self):
        cases = _facts(60, days_ago=20, no_result=2) + _facts(20, days_ago=2, no_result=6)
        alarms = drift.detect(cases, NOW)
        mine = [a for a in alarms if a.scope_type == "microscope" and a.metric == "no_result"]
        assert len(mine) == 1
        alarm = mine[0]
        assert (alarm.recent_events, alarm.recent_cases, alarm.baseline_events, alarm.baseline_cases) == (6, 20, 2, 60)
        assert alarm.recent_rate > alarm.upper_limit > alarm.baseline_rate
        assert "MIC-01" in alarm.message and "окраску" in alarm.message

    def test_stable_rates_stay_quiet(self):
        cases = _facts(60, days_ago=20, no_result=6) + _facts(20, days_ago=2, no_result=2)
        assert drift.detect(cases, NOW) == []

    def test_small_samples_and_single_events_are_not_alarms(self):
        assert drift.detect(_facts(60, days_ago=20) + _facts(8, days_ago=2, no_result=8), NOW) == []   # < 10 recent
        assert drift.detect(_facts(10, days_ago=20) + _facts(20, days_ago=2, no_result=10), NOW) == []  # < 20 baseline
        assert drift.detect(_facts(60, days_ago=20) + _facts(20, days_ago=2, no_result=2), NOW) == []   # < 3 events

    def test_zero_baseline_needs_more_than_one_bad_case(self):
        quiet = drift.detect(_facts(60, days_ago=20) + _facts(20, days_ago=2, no_result=2), NOW)
        loud = drift.detect(_facts(60, days_ago=20) + _facts(20, days_ago=2, no_result=4), NOW)
        assert quiet == [] and loud

    def test_scopes_are_separate(self):
        cases = (
            _facts(60, days_ago=20, microscope="MIC-01", operator="А")
            + _facts(20, days_ago=2, microscope="MIC-01", operator="А", discordant=8)
            + _facts(60, days_ago=20, microscope="MIC-02", operator="Б")
            + _facts(20, days_ago=2, microscope="MIC-02", operator="Б")
        )
        alarms = drift.detect(cases, NOW)
        assert {(a.scope_type, a.scope, a.metric) for a in alarms} == {
            ("microscope", "MIC-01", "discordant"),
            ("operator", "А", "discordant"),
        }

    def test_unjudged_cases_do_not_count(self):
        cases = _facts(60, days_ago=20) + [
            drift.CaseFacts(NOW - timedelta(days=1), "MIC-01", "А", False, None, None) for _ in range(30)
        ]
        assert drift.detect(cases, NOW) == []


def test_lab_radar_reports_drift_from_stored_cases(client, auth_headers, session_factory, organization, make_user):
    tech = make_user(UserRole.LAB_TECH, email="tech@lab.test")
    now = datetime.now(timezone.utc)
    with session_factory() as db:
        patient = Patient(organization_id=organization.id, pseudonym="PT-DRIFT")
        db.add(patient)
        db.flush()
        for i in range(60):
            failed = i >= 50                          # half of the 20 recent cases failed
            recent = i >= 40                          # 20 recent cases, 40 baseline
            created = now - timedelta(days=2 if recent else 20, minutes=i)
            case = Case(
                organization_id=organization.id, patient_id=patient.id, created_by_user_id=tech.id,
                case_id=f"CASE-2026-{i:06d}", sample_id=f"LAB-2026-{i:05d}", microscope_id="MIC-07",
                lifecycle_status=CaseLifecycle.FAILED if failed else CaseLifecycle.READY_FOR_REVIEW,
                consensus_status=None if failed else ConsensusStatus.GREEN,
                source_image_key="k", source_image_sha256="0" * 64, source_image_local_path="/tmp/x.png",
                source_image_media_type="image/png", source_image_bytes=1, created_at=created,
            )
            db.add(case)
            db.flush()
            db.add(Analysis(organization_id=organization.id, case_pk=case.id, requested_by_user_id=tech.id,
                            state=AnalysisState.FAILED if failed else AnalysisState.COMPLETED,
                            technical_agreement=None if failed else "full"))
        db.commit()

    payload = client.get("/api/analytics/lab-radar", headers=auth_headers(UserRole.LAB_DIRECTOR)).json()
    found = {(row["scope_type"], row["scope"], row["metric"]) for row in payload["drift"]}
    assert ("microscope", "MIC-07", "no_result") in found
    assert ("operator", "Lab Tech", "no_result") in found
