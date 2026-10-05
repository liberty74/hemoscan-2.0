"""Server-side sessions with rotating refresh tokens (audit item S01).

* Every login opens an `AuthSession` row; both tokens carry its id (`sid`).
* A refresh rotates the token: the session remembers the one refresh `jti`
  that is currently valid and issues a new one each time.
* Presenting a refresh token that was already rotated away means a copy of it
  exists somewhere else. The session is revoked outright and the event is
  audited — the legitimate user signs in again, the thief gets nothing.
* A short grace window tolerates the benign race of two browser tabs refreshing
  at once: the late request gets 409 and no tokens, and the session survives.
* Access tokens are checked against the session on every request, so signing
  out ends them immediately rather than when they expire.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db.enums import AuditAction
from ..db.models import AuthSession, User
from ..schemas import TokenPair
from ..security.tokens import TokenClaims, create_access_token, create_refresh_token
from . import audit

REUSE_GRACE_SECONDS = 20


@dataclass
class SessionError(Exception):
    status_code: int
    detail: str


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime | None:
    # SQLite hands back naive datetimes; everything here is UTC.
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=timezone.utc)


def _pair(user: User, sid: uuid.UUID, jti: str) -> TokenPair:
    settings = get_settings()
    return TokenPair(
        access_token=create_access_token(
            user_id=user.id, organization_id=user.organization_id, role=user.role.value, sid=str(sid)
        ),
        refresh_token=create_refresh_token(
            user_id=user.id, organization_id=user.organization_id, role=user.role.value, sid=str(sid), jti=jti
        ),
        expires_in_seconds=settings.access_token_minutes * 60,
    )


def open_session(db: Session, user: User, *, ip: str | None, user_agent: str | None) -> TokenPair:
    settings = get_settings()
    jti = uuid.uuid4().hex
    row = AuthSession(
        user_id=user.id,
        organization_id=user.organization_id,
        expires_at=_now() + timedelta(days=settings.refresh_token_days),
        last_used_at=_now(),
        refresh_jti=jti,
        ip_address=ip,
        user_agent=(user_agent or "")[:255] or None,
    )
    db.add(row)
    db.commit()
    return _pair(user, row.id, jti)


def _load(db: Session, sid: str | None) -> AuthSession | None:
    if not sid:
        return None
    try:
        return db.get(AuthSession, uuid.UUID(sid))
    except ValueError:
        return None


def _alive(row: AuthSession | None) -> bool:
    return row is not None and row.revoked_at is None and _aware(row.expires_at) > _now()


def ensure_active(db: Session, claims: TokenClaims) -> None:
    """Reject an access token whose session was signed out or revoked.

    Tokens without a session id predate server-side sessions; they are short
    lived and are let through until they expire.
    """
    if claims.sid is None:
        return
    row = _load(db, claims.sid)
    if not _alive(row) or row.user_id != claims.user_id:
        raise SessionError(401, "Session has ended. Sign in again.")


def rotate(db: Session, claims: TokenClaims, user: User, *, ip: str | None) -> TokenPair:
    row = _load(db, claims.sid)
    if row is None or row.user_id != user.id:
        raise SessionError(401, "Session is not recognised. Sign in again.")
    if not _alive(row):
        raise SessionError(401, "Session has ended. Sign in again.")
    if claims.jti != row.refresh_jti:
        rotated = _aware(row.rotated_at)
        if claims.jti == row.previous_jti and rotated and (_now() - rotated).total_seconds() <= REUSE_GRACE_SECONDS:
            raise SessionError(409, "Session was just refreshed by another request; use the newest token.")
        revoke(db, row, reason="refresh_reuse", actor_id=str(user.id), ip=ip,
               action=AuditAction.REFRESH_REUSE_DETECTED)
        db.commit()
        raise SessionError(401, "This refresh token was already used. The session was closed for safety; sign in again.")
    new_jti = uuid.uuid4().hex
    row.previous_jti = row.refresh_jti
    row.refresh_jti = new_jti
    row.rotated_at = _now()
    row.last_used_at = _now()
    db.commit()
    return _pair(user, row.id, new_jti)


def revoke(db: Session, row: AuthSession, *, reason: str, actor_id: str, ip: str | None = None,
           action: AuditAction = AuditAction.SESSION_REVOKED) -> None:
    """Revoke one session; the caller commits."""
    if row.revoked_at is not None:
        return
    row.revoked_at = _now()
    row.revoked_reason = reason
    audit.record(
        db,
        action=action,
        entity_type="auth_session",
        entity_id=str(row.id),
        organization_id=row.organization_id,
        actor_id=actor_id,
        payload={"reason": reason},
        ip_address=ip,
    )


def revoke_all(db: Session, user: User, *, reason: str, ip: str | None = None) -> int:
    rows = active_sessions(db, user)
    for row in rows:
        revoke(db, row, reason=reason, actor_id=str(user.id), ip=ip)
    return len(rows)


def active_sessions(db: Session, user: User) -> list[AuthSession]:
    rows = db.execute(
        select(AuthSession).where(AuthSession.user_id == user.id, AuthSession.revoked_at.is_(None))
    ).scalars().all()
    return sorted((r for r in rows if _alive(r)), key=lambda r: _aware(r.created_at) or _now(), reverse=True)


def get_own(db: Session, user: User, sid: uuid.UUID) -> AuthSession | None:
    row = db.get(AuthSession, sid)
    return row if row is not None and row.user_id == user.id else None
