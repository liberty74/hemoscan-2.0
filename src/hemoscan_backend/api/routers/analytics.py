"""Lab Radar and patient history.

Both screens used to render numbers invented in the browser. Everything here
is computed from rows the laboratory actually produced: if a metric cannot be
derived it is absent, never estimated. On a system whose whole claim is that a
model output is traceable to the pixels behind it, a plausible-looking
fabricated chart is worse than an empty one.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Iterable

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from ...db.enums import AlertSeverity, AnalysisState, CaseLifecycle, ConsensusStatus, ReviewDecision
from ...db.base import get_session
from ...db.models import (
    Alert,
    Analysis,
    Case,
    CaseBundleRevision,
    HumanReview,
    Patient,
    PriorStudy,
    User,
)
from ...schemas import (
    AgreementRow,
    DriftAlarmRow,
    LabRadarOut,
    MicroscopeRow,
    PatientTimelineOut,
    TimelinePoint,
)
from ...security import Permission, can_read_every_case
from ...services import drift
from ..deps import require

router = APIRouter(prefix="/api/analytics", tags=["analytics"])

DEFAULT_WINDOW_DAYS = 14


def _visible_cases(user: User) -> Select:
    """Cases this user may aggregate over — the same scope the case list uses."""

    query = select(Case).where(Case.organization_id == user.organization_id)
    if not can_read_every_case(user.role):
        query = query.where(Case.created_by_user_id == user.id)
    return query


def _latest_bundles(session: Session, cases: Iterable[Case]) -> dict[Any, dict]:
    """The newest sealed bundle per case, keyed by case primary key."""

    case_pks = [case.id for case in cases]
    if not case_pks:
        return {}

    revisions = (
        session.execute(
            select(CaseBundleRevision)
            .where(CaseBundleRevision.case_pk.in_(case_pks))
            .order_by(CaseBundleRevision.case_pk, CaseBundleRevision.revision)
        )
        .scalars()
        .all()
    )
    # Ordered ascending, so the last write per case wins.
    return {revision.case_pk: revision.bundle_json for revision in revisions}


def _day(moment: datetime) -> str:
    return moment.strftime("%d.%m")


def _latest_analyses(session: Session, cases: Iterable[Case]) -> dict[Any, Analysis]:
    case_pks = [case.id for case in cases]
    if not case_pks:
        return {}
    rows = session.execute(
        select(Analysis).where(Analysis.case_pk.in_(case_pks)).order_by(Analysis.created_at)
    ).scalars().all()
    return {analysis.case_pk: analysis for analysis in rows}


def _drift_alarms(session: Session, user: User) -> list[DriftAlarmRow]:
    """Process drift per microscope and operator; see services/drift.py."""

    now = datetime.now(timezone.utc)
    since = now - timedelta(days=drift.RECENT_DAYS + drift.BASELINE_DAYS)
    cases = session.execute(_visible_cases(user).where(Case.created_at >= since)).scalars().all()
    if not cases:
        return []
    bundles = _latest_bundles(session, cases)
    analyses = _latest_analyses(session, cases)
    names = {
        person.id: person.full_name
        for person in session.execute(
            select(User).where(User.id.in_({case.created_by_user_id for case in cases}))
        ).scalars()
    }
    facts = []
    for case in cases:
        analysis = analyses.get(case.id)
        bundle = bundles.get(case.id)
        created = case.created_at if case.created_at.tzinfo else case.created_at.replace(tzinfo=timezone.utc)
        quality = (bundle or {}).get("quality_summary") or {}
        facts.append(
            drift.CaseFacts(
                created_at=created,
                microscope=case.microscope_id,
                operator=names.get(case.created_by_user_id, "—"),
                no_result=(
                    case.consensus_status is ConsensusStatus.NO_RESULT
                    or case.lifecycle_status is CaseLifecycle.FAILED
                ),
                discordant=(
                    analysis.technical_agreement == "discordant"
                    if analysis is not None and analysis.state is AnalysisState.COMPLETED
                    else None
                ),
                unreadable=int(quality.get("unreadable_crop_count") or 0) > 0 if bundle else None,
            )
        )
    return [DriftAlarmRow(**asdict(alarm)) for alarm in drift.detect(facts, now)]


@router.get(
    "/lab-radar",
    response_model=LabRadarOut,
    summary="Laboratory quality aggregates over a recent window",
)
def lab_radar(
    days: Annotated[int, Query(ge=1, le=90)] = DEFAULT_WINDOW_DAYS,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.LAB_RADAR_READ)),
) -> LabRadarOut:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    cases = (
        session.execute(_visible_cases(user).where(Case.created_at >= since))
        .scalars()
        .all()
    )
    bundles = _latest_bundles(session, cases)

    analyses = {}
    if cases:
        for analysis in (
            session.execute(
                select(Analysis)
                .where(Analysis.case_pk.in_([c.id for c in cases]))
                .order_by(Analysis.created_at)
            )
            .scalars()
            .all()
        ):
            analyses[analysis.case_pk] = analysis

    per_day: dict[str, dict[str, int]] = defaultdict(
        lambda: {"cases": 0, "red": 0, "yellow": 0, "green": 0, "unreadable_crops": 0}
    )
    per_scope: dict[str, dict[str, int]] = defaultdict(
        lambda: {"cases": 0, "unreadable": 0, "discordant": 0, "red": 0, "graded": 0}
    )

    for case in cases:
        bundle = bundles.get(case.id)
        analysis = analyses.get(case.id)
        day = _day(case.created_at)
        scope = per_scope[case.microscope_id]

        per_day[day]["cases"] += 1
        scope["cases"] += 1

        if case.consensus_status is ConsensusStatus.RED:
            per_day[day]["red"] += 1
            scope["red"] += 1
        elif case.consensus_status is ConsensusStatus.YELLOW:
            per_day[day]["yellow"] += 1
        elif case.consensus_status is ConsensusStatus.GREEN:
            per_day[day]["green"] += 1

        if bundle:
            quality = bundle.get("quality_summary") or {}
            unreadable = int(quality.get("unreadable_crop_count") or 0)
            per_day[day]["unreadable_crops"] += unreadable
            scope["unreadable"] += unreadable
            scope["graded"] += 1

        # Discordance is a fact the Consensus Engine already recorded; it is
        # not re-derived here, so this chart and the case screen cannot
        # disagree about whether the two stacks matched.
        if analysis is not None and analysis.technical_agreement == "discordant":
            scope["discordant"] += 1

    def pct(part: int, whole: int) -> float:
        return round(100.0 * part / whole, 1) if whole else 0.0

    by_microscope = [
        MicroscopeRow(
            microscope=scope_id,
            cases=values["cases"],
            unreadable_crops=values["unreadable"],
            discordance_pct=pct(values["discordant"], values["cases"]),
            red_pct=pct(values["red"], values["cases"]),
            graded_cases=values["graded"],
        )
        for scope_id, values in sorted(per_scope.items())
    ]

    daily = [
        {"day": day, **values}
        for day, values in sorted(per_day.items(), key=lambda kv: kv[0])
    ]

    # Latency of the human response: raised until closed by a review. Only
    # resolved alerts count, because an alert still open has no duration yet.
    latency: dict[str, list[tuple[str, float]]] = defaultdict(list)
    alerts = (
        session.execute(
            select(Alert).where(
                Alert.organization_id == user.organization_id,
                Alert.created_at >= since,
                Alert.resolved_at.is_not(None),
            )
        )
        .scalars()
        .all()
    )
    for alert in alerts:
        minutes = (alert.resolved_at - alert.created_at).total_seconds() / 60.0
        kind = "critical" if alert.severity is AlertSeverity.CRITICAL else "standard"
        latency[_day(alert.created_at)].append((kind, round(minutes, 1)))

    review_latency = []
    for day in sorted(latency):
        entries = latency[day]
        crit = [m for kind, m in entries if kind == "critical"]
        std = [m for kind, m in entries if kind == "standard"]
        review_latency.append(
            {
                "day": day,
                "critical_minutes": round(sum(crit) / len(crit), 1) if crit else None,
                "standard_minutes": round(sum(std) / len(std), 1) if std else None,
            }
        )

    agreement, reasons = _review_agreement(session, cases)

    return LabRadarOut(
        window_days=days,
        total_cases=len(cases),
        graded_cases=sum(1 for case in cases if case.id in bundles),
        by_microscope=by_microscope,
        daily=daily,
        review_latency=review_latency,
        review_agreement=agreement,
        rejection_reasons=reasons,
        drift=_drift_alarms(session, user),
    )


def _review_agreement(session: Session, cases: list[Case]) -> tuple[list[AgreementRow], list[dict]]:
    """Physician decision against the consensus colour, latest review per case.

    This is the pilot's central number: how often a doctor who looked confirms
    what the system flagged. The colour is read from the case as the Consensus
    Engine wrote it; nothing here re-derives or changes it.
    """
    from hemoscan.precision.intervals import wilson_interval

    if not cases:
        return [], []
    latest: dict = {}
    for review in (
        session.execute(
            select(HumanReview)
            .where(HumanReview.case_pk.in_([c.id for c in cases]))
            .order_by(HumanReview.created_at)
        )
        .scalars()
        .all()
    ):
        latest[review.case_pk] = review

    counts: dict = defaultdict(lambda: defaultdict(int))
    reasons: dict = defaultdict(int)
    for review in latest.values():
        # The colour the reviewer actually saw, snapshotted at review time.
        status_value = review.consensus_status_at_review
        counts[status_value][review.decision] += 1
        if review.decision is ReviewDecision.NOT_CONFIRMED and review.reason_code is not None:
            reasons[review.reason_code.value] += 1

    rows = []
    for status_value in (ConsensusStatus.RED, ConsensusStatus.YELLOW, ConsensusStatus.GREEN, ConsensusStatus.NO_RESULT):
        c = counts.get(status_value)
        if not c:
            continue
        confirmed = c[ReviewDecision.CONFIRMED_FOR_FURTHER_REVIEW]
        rejected = c[ReviewDecision.NOT_CONFIRMED]
        decided = confirmed + rejected
        rate = round(confirmed / decided, 4) if decided else None
        interval = [round(x, 4) for x in wilson_interval(confirmed, decided)] if decided else None
        rows.append(
            AgreementRow(
                status=status_value,
                reviewed=sum(c.values()),
                confirmed=confirmed,
                not_confirmed=rejected,
                insufficient_material=c[ReviewDecision.INSUFFICIENT_MATERIAL],
                technical_failure=c[ReviewDecision.TECHNICAL_FAILURE],
                confirm_rate=rate,
                confirm_interval=interval,
            )
        )
    ranked = sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))
    return rows, [{"reason": r, "count": n} for r, n in ranked]


@router.get(
    "/patient-timeline",
    response_model=PatientTimelineOut,
    summary="Every case recorded for one pseudonymous patient",
)
def patient_timeline(
    pseudonym: Annotated[str | None, Query()] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.BUNDLE_READ)),
) -> PatientTimelineOut:
    """History for a single patient, newest last.

    Requires `bundle:read`: a per-patient trend is clinical evidence about one
    person, not an operational statistic.
    """

    # Only patients with at least one case this user may see. A pseudonym can
    # outlive its cases — an upload that failed validation still created the
    # patient row — and offering one with nothing to plot looks like the screen
    # is broken.
    charted = (
        session.execute(
            select(Patient)
            .join(Case, Case.patient_id == Patient.id)
            .where(Patient.organization_id == user.organization_id)
            .where(Case.id.in_(_visible_cases(user).with_only_columns(Case.id)))
            .order_by(Case.created_at.desc())
        )
        .scalars()
        .unique()
        .all()
    )
    # A patient known only from imported history (ЛИС/CSV, no smear analysed
    # here yet) still has a trend worth plotting. Offered only to roles that
    # may read every case in the organisation: the import is organisation-wide
    # data, not something a single technician produced.
    if can_read_every_case(user.role):
        imported_only = (
            session.execute(
                select(Patient)
                .join(PriorStudy, PriorStudy.patient_id == Patient.id)
                .where(Patient.organization_id == user.organization_id)
                .where(PriorStudy.organization_id == user.organization_id)
                .order_by(PriorStudy.collected_at.desc())
            )
            .scalars()
            .unique()
            .all()
        )
        known = {p.id for p in charted}
        charted = list(charted) + [p for p in imported_only if p.id not in known]

    if not charted:
        return PatientTimelineOut(pseudonym=None, available=[], points=[])

    # Ordered by most recent case, so the default selection is the patient the
    # laboratory actually worked on last.
    available = list(dict.fromkeys(p.pseudonym for p in charted))
    chosen = (pseudonym or available[0]).strip().upper()
    patient = next((p for p in charted if p.pseudonym == chosen), None)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Пациент {chosen!r} не найден или у него нет доступных кейсов.",
        )

    cases = (
        session.execute(
            _visible_cases(user)
            .where(Case.patient_id == patient.id)
            .order_by(Case.created_at)
        )
        .scalars()
        .all()
    )
    bundles = _latest_bundles(session, cases)

    points = []
    for case in cases:
        bundle = bundles.get(case.id)
        oval_pct: float | None = None
        all_like: int | None = None

        if bundle:
            cells = bundle.get("cells_analysis") or []
            rbc = [c for c in cells if c.get("canonical_type") == "RBC"]
            if rbc:
                oval = sum(
                    1
                    for cell in rbc
                    if any(
                        a.get("expert_role") == "oval"
                        and a.get("decision") not in (None, "negative", "not_candidate")
                        for a in cell.get("expert_assessments") or []
                    )
                )
                oval_pct = round(100.0 * oval / len(rbc), 1)

            all_like = sum(
                1
                for cell in cells
                if any(
                    a.get("expert_role") == "leukemia"
                    and a.get("decision") not in (None, "negative", "not_candidate")
                    for a in cell.get("expert_assessments") or []
                )
            )

        points.append(
            TimelinePoint(
                case_id=case.case_id,
                kind="case",
                date=case.created_at,
                status=case.consensus_status,
                hb=case.cbc_hb,
                mcv=case.cbc_mcv,
                wbc=case.cbc_wbc,
                plt=case.cbc_plt,
                oval_pct=oval_pct,
                all_like=all_like,
            )
        )

    # Imported history (Stage 8). Deliberately given no status and no cell
    # counts: nothing was analysed, so presenting a colour or an oval share
    # would invent an examination that never happened.
    prior = (
        session.execute(
            select(PriorStudy)
            .where(PriorStudy.patient_id == patient.id)
            .order_by(PriorStudy.collected_at)
        )
        .scalars()
        .all()
    )
    points += [
        TimelinePoint(
            case_id=None,
            kind="prior_study",
            date=study.collected_at,
            status=None,
            hb=study.cbc_hb,
            mcv=study.cbc_mcv,
            wbc=study.cbc_wbc,
            plt=study.cbc_plt,
            oval_pct=None,
            all_like=None,
            source=study.source or None,
        )
        for study in prior
    ]
    # One chronological series. Sorting after the merge is what lets an
    # imported result sit between two cases rather than in a block after them.
    points.sort(key=lambda p: p.date)

    return PatientTimelineOut(pseudonym=chosen, available=available, points=points)
