"""JWT access and refresh tokens."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import jwt

from ..config import get_settings

# `mfa` is the short-lived challenge token issued after a correct password but
# before the second factor. It grants nothing except the right to complete or
# begin MFA.
TokenType = Literal["access", "refresh", "mfa"]
MfaPurpose = Literal["verify", "enroll"]

# Long enough to open an authenticator app and scan a QR code, short enough
# that a leaked challenge token is not a standing credential.
MFA_CHALLENGE_MINUTES = 10


class TokenError(Exception):
    """Raised when a token is absent, malformed, expired or of the wrong type."""


@dataclass(frozen=True)
class TokenClaims:
    user_id: uuid.UUID
    organization_id: uuid.UUID
    role: str
    token_type: TokenType
    expires_at: datetime
    jti: str
    mfa_purpose: MfaPurpose | None = None
    # Server-side session this token belongs to (absent on MFA challenges and
    # on tokens minted before sessions existed).
    sid: str | None = None


def _encode(
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    role: str,
    token_type: TokenType,
    lifetime: timedelta,
    mfa_purpose: MfaPurpose | None = None,
    sid: str | None = None,
    jti: str | None = None,
) -> str:
    settings = get_settings()
    issued_at = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "org": str(organization_id),
        "role": role,
        "typ": token_type,
        "iat": issued_at,
        "exp": issued_at + lifetime,
        # A unique ID per token, so a future revocation list can name one
        # token without invalidating every session the user holds.
        "jti": jti or uuid.uuid4().hex,
    }
    if sid is not None:
        payload["sid"] = sid
    if mfa_purpose is not None:
        payload["mfa"] = mfa_purpose
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def create_access_token(
    *, user_id: uuid.UUID, organization_id: uuid.UUID, role: str, sid: str | None = None
) -> str:
    settings = get_settings()
    return _encode(
        user_id=user_id,
        organization_id=organization_id,
        role=role,
        token_type="access",
        lifetime=timedelta(minutes=settings.access_token_minutes),
        sid=sid,
    )


def create_refresh_token(
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    role: str,
    sid: str | None = None,
    jti: str | None = None,
) -> str:
    settings = get_settings()
    return _encode(
        user_id=user_id,
        organization_id=organization_id,
        role=role,
        token_type="refresh",
        lifetime=timedelta(days=settings.refresh_token_days),
        sid=sid,
        jti=jti,
    )


def create_mfa_challenge_token(
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    role: str,
    purpose: MfaPurpose,
) -> str:
    """Issue the intermediate token handed out after a correct password."""

    return _encode(
        user_id=user_id,
        organization_id=organization_id,
        role=role,
        token_type="mfa",
        lifetime=timedelta(minutes=MFA_CHALLENGE_MINUTES),
        mfa_purpose=purpose,
    )


def decode_token(token: str, *, expected_type: TokenType) -> TokenClaims:
    """Decode and validate a token, or raise `TokenError`."""

    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub", "typ"]},
        )
    except jwt.ExpiredSignatureError as error:
        raise TokenError("Token has expired.") from error
    except jwt.InvalidTokenError as error:
        raise TokenError("Token is invalid.") from error

    # A refresh token presented as an access token would silently extend the
    # access lifetime from minutes to days, so the type is checked explicitly.
    if payload.get("typ") != expected_type:
        raise TokenError(
            f"Expected a {expected_type} token, received {payload.get('typ')!r}."
        )

    purpose = payload.get("mfa")
    if expected_type == "mfa" and purpose not in ("verify", "enroll"):
        raise TokenError("MFA token has no valid purpose.")

    try:
        return TokenClaims(
            user_id=uuid.UUID(str(payload["sub"])),
            organization_id=uuid.UUID(str(payload["org"])),
            role=str(payload["role"]),
            token_type=expected_type,
            expires_at=datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc),
            jti=str(payload.get("jti", "")),
            mfa_purpose=purpose if expected_type == "mfa" else None,
            sid=str(payload["sid"]) if payload.get("sid") else None,
        )
    except (KeyError, ValueError) as error:
        raise TokenError("Token payload is malformed.") from error
