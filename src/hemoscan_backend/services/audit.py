"""Audit trail writer.

Every state-changing action passes through here. The audit log is append-only
by construction: this module offers no update or delete, and no router imports
the ORM class directly to write one.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.orm import Session

from ..db.enums import ActorType, AuditAction
from ..db.models import AuditLogEntry


def record(
    session: Session,
    *,
    action: AuditAction,
    entity_type: str,
    entity_id: str,
    organization_id: uuid.UUID | None,
    actor_id: str,
    actor_type: ActorType = ActorType.USER,
    payload: dict[str, Any] | None = None,
    ip_address: str | None = None,
) -> AuditLogEntry:
    """Append one entry. The caller owns the surrounding transaction, so the
    audit record commits with the action it describes, or not at all."""

    entry = AuditLogEntry(
        organization_id=organization_id,
        actor_type=actor_type,
        actor_id=actor_id,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        payload=payload,
        ip_address=ip_address,
    )
    session.add(entry)
    return entry
