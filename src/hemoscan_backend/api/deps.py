"""Shared FastAPI dependencies: session, current user, permission gates."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from ..db.base import get_session
from ..db.models import User
from ..security import (
    Permission,
    TokenError,
    decode_token,
    has_permission,
    role_requires_mfa,
)
from ..services import sessions as session_service

bearer_scheme = HTTPBearer(auto_error=False)

CREDENTIALS_EXCEPTION = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated.",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    session: Session = Depends(get_session),
) -> User:
    if credentials is None or not credentials.credentials:
        raise CREDENTIALS_EXCEPTION
    try:
        claims = decode_token(credentials.credentials, expected_type="access")
    except TokenError as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(error),
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    user = session.get(User, claims.user_id)
    if user is None or not user.is_active:
        raise CREDENTIALS_EXCEPTION
    # Signing out, "sign out everywhere" and refresh-token reuse all end the
    # session; its access tokens stop here instead of living out their minutes.
    try:
        session_service.ensure_active(session, claims)
    except session_service.SessionError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail=error.detail,
            headers={"WWW-Authenticate": "Bearer"},
        ) from error
    # A token minted before the user was moved between organizations must not
    # keep granting access to the previous tenant's cases.
    if user.organization_id != claims.organization_id or user.role.value != claims.role:
        raise CREDENTIALS_EXCEPTION
    # Checked on every request, not only at login: an admin who clears a
    # clinician's second factor must invalidate the sessions that factor
    # protected, including tokens already in circulation.
    if role_requires_mfa(user.role) and not user.mfa_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Role '{user.role.value}' requires multi-factor authentication. "
                "Enrol at /api/auth/mfa/enroll."
            ),
        )
    return user


def require(permission: Permission) -> Callable[[User], User]:
    """Build a dependency that rejects users lacking `permission`."""

    def guard(user: User = Depends(get_current_user)) -> User:
        if not has_permission(user.role, permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role.value}' lacks permission '{permission.value}'.",
            )
        return user

    return guard


def client_ip(request: Request) -> str | None:
    """Record the connected peer, not a caller-supplied forwarding header.

    A deployment that needs original addresses must configure trusted proxies
    at the ASGI server boundary. Blindly accepting X-Forwarded-For lets a
    direct caller forge the audit trail.
    """

    return request.client.host if request.client else None
