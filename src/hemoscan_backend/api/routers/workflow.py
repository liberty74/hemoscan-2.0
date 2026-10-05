"""Alert queue and task board.

Alerts are read and closed here; they are never created here. Only the worker
raises an alert, and only from a sealed consensus result.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from ...db.base import get_session
from ...db.enums import (
    AlertSeverity,
    AlertStatus,
    AuditAction,
    TaskPriority,
    TaskStatus,
)
from ...db.models import Alert, AlertNotification, AuditLogEntry, Case, Task, User
from ...schemas import (
    AcknowledgeAlertRequest,
    AlertListOut,
    AlertOut,
    AlertTimelineEvent,
    AlertTimelineOut,
    AssignTaskRequest,
    TaskListOut,
    TaskOut,
    UpdateTaskStatusRequest,
)
from ...security import Permission, can_read_every_case
from ...services import audit
from ..deps import client_ip, require

router = APIRouter(prefix="/api", tags=["workflow"])


def _scoped_case_ids(session: Session, user: User) -> Select | None:
    """Restrict alerts and tasks to the cases the user may see."""

    if can_read_every_case(user.role):
        return None
    return select(Case.id).where(
        Case.organization_id == user.organization_id,
        Case.created_by_user_id == user.id,
    )


# --- Alerts ---


@router.get("/alerts", response_model=AlertListOut, summary="Alert queue")
def list_alerts(
    alert_status: Annotated[AlertStatus | None, Query(alias="status")] = None,
    severity: Annotated[AlertSeverity | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.ALERT_READ)),
) -> AlertListOut:
    statement = select(Alert).where(Alert.organization_id == user.organization_id)
    scope = _scoped_case_ids(session, user)
    if scope is not None:
        statement = statement.where(Alert.case_pk.in_(scope))
    if alert_status is not None:
        statement = statement.where(Alert.status == alert_status)
    if severity is not None:
        statement = statement.where(Alert.severity == severity)

    total = session.execute(
        select(func.count()).select_from(statement.subquery())
    ).scalar_one()

    # Surfaced separately so a dashboard can show the number that matters
    # without paging through the whole queue.
    critical_statement = select(func.count()).select_from(
        select(Alert)
        .where(
            Alert.organization_id == user.organization_id,
            Alert.status == AlertStatus.OPEN,
            Alert.severity == AlertSeverity.CRITICAL,
        )
        .subquery()
    )
    open_critical = session.execute(critical_statement).scalar_one()

    rows = (
        session.execute(
            statement.order_by(Alert.severity, Alert.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return AlertListOut(
        items=[AlertOut.model_validate(row) for row in rows],
        total=int(total),
        open_critical=int(open_critical),
    )


def _utc(moment: datetime) -> datetime:
    # SQLite returns naive UTC timestamps; PostgreSQL returns aware ones.
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


@router.get(
    "/alerts/{alert_id}/timeline",
    response_model=AlertTimelineOut,
    summary="Who was notified, who acknowledged, how long it took",
)
def alert_timeline(
    alert_id: uuid.UUID,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.ALERT_READ)),
) -> AlertTimelineOut:
    alert = session.get(Alert, alert_id)
    scope = _scoped_case_ids(session, user)
    if (
        alert is None
        or alert.organization_id != user.organization_id
        or (scope is not None and alert.case_pk not in set(session.execute(scope).scalars()))
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")

    raised = _utc(alert.created_at)
    events = [AlertTimelineEvent(at=raised, kind="raised", detail=alert.code)]
    notices = (
        session.execute(
            select(AlertNotification)
            .where(AlertNotification.alert_pk == alert.id)
            .order_by(AlertNotification.sent_at)
        )
        .scalars()
        .all()
    )
    for notice in notices:
        events.append(
            AlertTimelineEvent(
                at=_utc(notice.sent_at),
                kind="notified" if notice.delivered else "notify_failed",
                level=notice.level,
                channel=notice.channel,
                recipient=notice.recipient,
                detail=notice.error,
            )
        )

    def _name(user_id: uuid.UUID | None) -> str | None:
        person = session.get(User, user_id) if user_id else None
        return person.full_name if person else None

    if alert.acknowledged_at:
        note = session.execute(
            select(AuditLogEntry.payload)
            .where(
                AuditLogEntry.entity_type == "alert",
                AuditLogEntry.entity_id == str(alert.id),
                AuditLogEntry.action == AuditAction.ALERT_ACKNOWLEDGED,
            )
            .order_by(AuditLogEntry.created_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        events.append(
            AlertTimelineEvent(
                at=_utc(alert.acknowledged_at),
                kind="acknowledged",
                actor=_name(alert.acknowledged_by_user_id),
                detail=(note or {}).get("note") or None,
            )
        )
    if alert.resolved_at:
        events.append(
            AlertTimelineEvent(
                at=_utc(alert.resolved_at), kind="resolved", actor=_name(alert.resolved_by_user_id)
            )
        )
    events.sort(key=lambda event: event.at)

    def _minutes(moment: datetime | None) -> float | None:
        return round((_utc(moment) - raised).total_seconds() / 60, 1) if moment else None

    first_notice = next((_utc(n.sent_at) for n in notices if n.delivered), None)
    return AlertTimelineOut(
        alert_id=alert.id,
        status=alert.status,
        events=events,
        minutes_to_first_notice=_minutes(first_notice),
        minutes_to_acknowledge=_minutes(alert.acknowledged_at),
        minutes_to_resolve=_minutes(alert.resolved_at),
    )


@router.post(
    "/alerts/{alert_id}/acknowledge",
    response_model=AlertOut,
    summary="Acknowledge an alert (does not resolve it)",
)
def acknowledge_alert(
    alert_id: uuid.UUID,
    payload: AcknowledgeAlertRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.ALERT_ACKNOWLEDGE)),
) -> AlertOut:
    alert = session.get(Alert, alert_id)
    if alert is None or alert.organization_id != user.organization_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")

    if alert.status is AlertStatus.RESOLVED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This alert is already resolved.",
        )

    # Acknowledging says "a human has seen this", not "this is handled".
    # Resolution happens only through a submitted review, so an alert cannot
    # be silenced without a recorded clinical decision.
    alert.status = AlertStatus.ACKNOWLEDGED
    alert.acknowledged_by_user_id = user.id
    alert.acknowledged_at = datetime.now(timezone.utc)

    audit.record(
        session,
        action=AuditAction.ALERT_ACKNOWLEDGED,
        entity_type="alert",
        entity_id=str(alert.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={"note": payload.note, "code": alert.code},
        ip_address=client_ip(request),
    )
    session.commit()
    session.refresh(alert)
    return AlertOut.model_validate(alert)


# --- Tasks ---


@router.get("/tasks", response_model=TaskListOut, summary="Task board")
def list_tasks(
    task_status: Annotated[TaskStatus | None, Query(alias="status")] = None,
    priority: Annotated[TaskPriority | None, Query()] = None,
    assigned_to_me: Annotated[bool, Query()] = False,
    unassigned: Annotated[bool, Query()] = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.TASK_READ)),
) -> TaskListOut:
    statement = select(Task).where(Task.organization_id == user.organization_id)
    scope = _scoped_case_ids(session, user)
    if scope is not None:
        statement = statement.where(Task.case_pk.in_(scope))
    if task_status is not None:
        statement = statement.where(Task.status == task_status)
    if priority is not None:
        statement = statement.where(Task.priority == priority)
    if assigned_to_me:
        statement = statement.where(Task.assigned_to_user_id == user.id)
    if unassigned:
        statement = statement.where(Task.assigned_to_user_id.is_(None))

    total = session.execute(
        select(func.count()).select_from(statement.subquery())
    ).scalar_one()
    rows = (
        session.execute(
            statement.order_by(Task.priority, Task.due_at.asc().nulls_last())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return TaskListOut(
        items=[TaskOut.model_validate(row) for row in rows], total=int(total)
    )


@router.post("/tasks/{task_id}/claim", response_model=TaskOut, summary="Take a task")
def claim_task(
    task_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.TASK_CLAIM)),
) -> TaskOut:
    task = session.get(Task, task_id)
    if task is None or task.organization_id != user.organization_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
    if task.status in (TaskStatus.DONE, TaskStatus.CANCELLED):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="This task is already closed."
        )
    if task.assigned_to_user_id not in (None, user.id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This task is already assigned to someone else.",
        )

    task.assigned_to_user_id = user.id
    task.status = TaskStatus.IN_PROGRESS
    audit.record(
        session,
        action=AuditAction.TASK_ASSIGNED,
        entity_type="task",
        entity_id=str(task.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={"claimed": True},
        ip_address=client_ip(request),
    )
    session.commit()
    session.refresh(task)
    return TaskOut.model_validate(task)


@router.post("/tasks/{task_id}/assign", response_model=TaskOut, summary="Assign a task")
def assign_task(
    task_id: uuid.UUID,
    payload: AssignTaskRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.TASK_ASSIGN)),
) -> TaskOut:
    task = session.get(Task, task_id)
    if task is None or task.organization_id != user.organization_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
    if task.status in (TaskStatus.DONE, TaskStatus.CANCELLED):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="This task is already closed."
        )

    if payload.assigned_to_user_id is not None:
        assignee = session.get(User, payload.assigned_to_user_id)
        if assignee is None or assignee.organization_id != user.organization_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Assignee not found."
            )
        task.assigned_to_user_id = assignee.id
        task.status = TaskStatus.IN_PROGRESS
    else:
        task.assigned_to_user_id = None
        task.status = TaskStatus.OPEN

    task.assigned_by_user_id = user.id
    audit.record(
        session,
        action=AuditAction.TASK_ASSIGNED,
        entity_type="task",
        entity_id=str(task.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={"assigned_to": str(payload.assigned_to_user_id or "")},
        ip_address=client_ip(request),
    )
    session.commit()
    session.refresh(task)
    return TaskOut.model_validate(task)


@router.post(
    "/tasks/{task_id}/status",
    response_model=TaskOut,
    summary="Update a task's own status",
)
def update_task_status(
    task_id: uuid.UUID,
    payload: UpdateTaskStatusRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.TASK_CLAIM)),
) -> TaskOut:
    task = session.get(Task, task_id)
    if task is None or task.organization_id != user.organization_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")

    # A critical review task is discharged by reviewing the case, not by
    # ticking a box: closing it here would let a Red case lose its obligation
    # without any recorded clinical decision.
    if payload.status is TaskStatus.DONE and task.alert_pk is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "A task attached to an alert is completed by submitting a "
                "review for the case, not by changing its status."
            ),
        )
    if payload.status is TaskStatus.CANCELLED and task.alert_pk is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A task attached to an alert cannot be cancelled.",
        )

    task.status = payload.status
    if payload.status is TaskStatus.DONE:
        task.completed_at = datetime.now(timezone.utc)
        task.completed_by_user_id = user.id

    audit.record(
        session,
        action=AuditAction.TASK_COMPLETED,
        entity_type="task",
        entity_id=str(task.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={"status": payload.status.value, "note": payload.note},
        ip_address=client_ip(request),
    )
    session.commit()
    session.refresh(task)
    return TaskOut.model_validate(task)
