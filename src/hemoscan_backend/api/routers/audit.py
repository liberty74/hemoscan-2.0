"""Audit log read access.

Read-only by construction: this module imports no write path, and reading the
log is itself an audited event.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ...db.base import get_session
from ...db.enums import AuditAction
from ...db.models import AuditLogEntry, User
from ...schemas import AuditEntryOut, AuditListOut
from ...security import Permission
from ...services import audit as audit_service
from ..deps import client_ip, require

router = APIRouter(prefix="/api/audit", tags=["audit"])


@router.get("", response_model=AuditListOut, summary="Read the audit trail")
def list_audit_entries(
    request: Request,
    action: Annotated[AuditAction | None, Query()] = None,
    entity_type: Annotated[str | None, Query(max_length=64)] = None,
    entity_id: Annotated[str | None, Query(max_length=128)] = None,
    actor_id: Annotated[str | None, Query(max_length=128)] = None,
    since: Annotated[datetime | None, Query()] = None,
    until: Annotated[datetime | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.AUDIT_READ)),
) -> AuditListOut:
    statement = select(AuditLogEntry).where(
        AuditLogEntry.organization_id == user.organization_id
    )
    if action is not None:
        statement = statement.where(AuditLogEntry.action == action)
    if entity_type:
        statement = statement.where(AuditLogEntry.entity_type == entity_type)
    if entity_id:
        statement = statement.where(AuditLogEntry.entity_id == entity_id)
    if actor_id:
        statement = statement.where(AuditLogEntry.actor_id == actor_id)
    if since is not None:
        statement = statement.where(AuditLogEntry.created_at >= since)
    if until is not None:
        statement = statement.where(AuditLogEntry.created_at <= until)

    total = session.execute(
        select(func.count()).select_from(statement.subquery())
    ).scalar_one()
    rows = (
        session.execute(
            statement.order_by(AuditLogEntry.created_at.desc()).limit(limit).offset(offset)
        )
        .scalars()
        .all()
    )

    # Reading the trail is itself auditable: an investigator's access to a
    # case history is part of that history.
    audit_service.record(
        session,
        action=AuditAction.AUDIT_READ,
        entity_type="audit_log",
        entity_id=entity_id or "query",
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={
            "filter_action": action.value if action else None,
            "filter_entity_type": entity_type,
            "returned": len(rows),
        },
        ip_address=client_ip(request),
    )
    session.commit()

    return AuditListOut(
        items=[AuditEntryOut.model_validate(row) for row in rows],
        total=int(total),
        limit=limit,
        offset=offset,
    )
