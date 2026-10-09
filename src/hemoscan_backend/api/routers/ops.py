"""Operations panel: queue, analysis time, failures and disk (plan §14.3).

`/api/health` answers "is it up" for an orchestrator. This answers "is it
healthy" for the people running the laboratory's installation: how long the
queue is, how long an analysis takes, what failed recently, whether a run is
stuck, how much disk is left. Every figure comes from rows and the file
system; nothing is estimated. Analyses are counted for the caller's
organization only; the queue and the disk are shared infrastructure.
"""

from __future__ import annotations

import math
import shutil
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ...config import get_settings
from ...db.base import get_session
from ...db.enums import AnalysisState
from ...db.models import Analysis, Case, User
from ...queue import QueueError, get_queue
from ...schemas import OpsDisk, OpsDuration, OpsFailure, OpsMetricsOut
from ...security import Permission
from ..deps import require

router = APIRouter(prefix="/api/ops", tags=["operations"])

STUCK_AFTER = timedelta(minutes=30)
LOW_DISK_FRACTION = 0.10
ERROR_PREVIEW = 300


def _utc(moment: datetime | None) -> datetime | None:
    # SQLite hands back naive datetimes; every timestamp here is written in UTC.
    if moment is None:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _duration(values: list[float]) -> OpsDuration:
    if not values:
        return OpsDuration(count=0)
    ordered = sorted(values)

    def rank(q: float) -> float:
        # nearest rank: the smallest value with at least q of the runs at or below it
        return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]

    return OpsDuration(
        count=len(ordered),
        median_seconds=round(rank(0.5), 1),
        p95_seconds=round(rank(0.95), 1),
        max_seconds=round(ordered[-1], 1),
    )


@router.get("/metrics", response_model=OpsMetricsOut)
def metrics(
    hours: Annotated[int, Query(ge=1, le=168)] = 24,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.SYSTEM_METRICS_READ)),
) -> OpsMetricsOut:
    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=hours)
    own = Analysis.organization_id == user.organization_id

    by_state = {state.value: 0 for state in AnalysisState}
    for state, count in session.execute(
        select(Analysis.state, func.count()).where(own).group_by(Analysis.state)
    ):
        by_state[state.value] = count

    recent = (
        session.execute(
            select(Analysis).where(own, Analysis.finished_at.is_not(None), Analysis.finished_at >= since)
        )
        .scalars()
        .all()
    )
    completed = [a for a in recent if a.state == AnalysisState.COMPLETED]
    failed = [a for a in recent if a.state == AnalysisState.FAILED]
    run_times = [
        (_utc(a.finished_at) - _utc(a.started_at)).total_seconds()
        for a in completed
        if a.started_at is not None
    ]
    waits = [
        (_utc(a.started_at) - _utc(a.created_at)).total_seconds()
        for a in completed
        if a.started_at is not None and a.created_at is not None
    ]

    open_runs = (
        session.execute(
            select(Analysis).where(
                own,
                Analysis.state.in_(
                    [AnalysisState.QUEUED, AnalysisState.RUNNING_INFERENCE, AnalysisState.BUILDING_BUNDLE]
                ),
            )
        )
        .scalars()
        .all()
    )
    stuck = sum(
        1
        for a in open_runs
        if a.state != AnalysisState.QUEUED and a.started_at and now - _utc(a.started_at) > STUCK_AFTER
    )
    waiting_long = sum(
        1 for a in open_runs if a.state == AnalysisState.QUEUED and now - _utc(a.created_at) > STUCK_AFTER
    )

    case_ids = {
        case.id: case.case_id
        for case in session.execute(select(Case).where(Case.id.in_([a.case_pk for a in failed]))).scalars()
    } if failed else {}
    failures = [
        OpsFailure(
            analysis_id=str(a.id),
            case_id=case_ids.get(a.case_pk, ""),
            finished_at=_utc(a.finished_at),
            attempts=a.attempts,
            error=(a.error_message or "")[:ERROR_PREVIEW],
        )
        for a in sorted(failed, key=lambda a: _utc(a.finished_at), reverse=True)[:5]
    ]

    queue = get_queue()
    queue_ok = queue.ping()
    try:
        depth = queue.depth() if queue_ok else None
    except QueueError:
        depth = None

    root = get_settings().project_root
    usage = shutil.disk_usage(root)
    finished = len(completed) + len(failed)

    return OpsMetricsOut(
        generated_at=now,
        window_hours=hours,
        queue_ok=queue_ok,
        queue_depth=depth,
        analyses_by_state=by_state,
        completed_in_window=len(completed),
        failed_in_window=len(failed),
        failure_rate=round(len(failed) / finished, 4) if finished else None,
        run_time=_duration(run_times),
        queue_wait=_duration(waits),
        stuck_running=stuck,
        queued_over_30_min=waiting_long,
        recent_failures=failures,
        disk=OpsDisk(
            total_gb=round(usage.total / 2**30, 1),
            free_gb=round(usage.free / 2**30, 1),
            free_fraction=round(usage.free / usage.total, 4),
            low=usage.free / usage.total < LOW_DISK_FRACTION,
        ),
    )
