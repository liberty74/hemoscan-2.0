"""Authentication, multi-factor enrolment and user administration.

A correct password is never sufficient for a role that can adjudicate a model
signal or administer the platform. Those roles receive only a short-lived
challenge token until the second factor is satisfied (steps.md Этап 4).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...config import get_settings
from ...security.throttle import (
    ThrottleLocked,
    ThrottlePolicy,
    account_key,
    get_throttle,
    ip_key,
    mfa_key,
)
from ...db.base import get_session
from ...db.enums import ActorType, AuditAction
from ...db.models import User
from ...schemas import (
    CreateUserRequest,
    LoginRequest,
    LoginResponse,
    MfaActivateRequest,
    MfaChallenge,
    MfaEnrollRequest,
    MfaEnrollResponse,
    MfaVerifyRequest,
    RefreshRequest,
    SessionOut,
    TokenPair,
    UserOut,
)
from ...security import (
    MfaError,
    Permission,
    TokenError,
    WeakPasswordError,
    consume_recovery_code,
    create_access_token,
    create_mfa_challenge_token,
    create_refresh_token,
    decode_token,
    hash_password,
    hash_recovery_codes,
    needs_rehash,
    permissions_for,
    role_requires_mfa,
    start_enrollment,
    verify_password,
    verify_totp,
)
from ...services import audit
from ...services import sessions as session_service
from ..deps import bearer_scheme, client_ip, get_current_user, require

router = APIRouter(prefix="/api/auth", tags=["auth"])

#: The refresh token also travels as an HttpOnly cookie (audit S01): script on
#: the page — including injected script — cannot read it, and it is sent only
#: to the auth endpoints of this site. The body still carries it for clients
#: that are not browsers (the CyberDeck, scripts).
REFRESH_COOKIE = "hemoscan_refresh"
REFRESH_COOKIE_PATH = "/api/auth"
#: A cookie-authenticated refresh must carry this header. A form or image on
#: another site cannot set it, and a cross-origin fetch that sets it is stopped
#: by CORS before it is sent — so the cookie alone never refreshes a session.
REFRESH_HEADER = "X-HemoScan-Refresh"


def _set_refresh_cookie(response: Response, refresh_token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        REFRESH_COOKIE,
        refresh_token,
        max_age=settings.refresh_token_days * 24 * 3600,
        path=REFRESH_COOKIE_PATH,
        httponly=True,
        secure=settings.deployment_mode == "production",
        samesite="strict",
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(REFRESH_COOKIE, path=REFRESH_COOKIE_PATH)


def _signed_in(response: Response, result: LoginResponse) -> LoginResponse:
    if result.tokens is not None:
        _set_refresh_cookie(response, result.tokens.refresh_token)
    return result


def _to_user_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        organization_id=user.organization_id,
        is_active=user.is_active,
        permissions=sorted(item.value for item in permissions_for(user.role)),
        mfa_enabled=user.mfa_enabled,
        mfa_required=role_requires_mfa(user.role),
    )


def _issue_tokens(user: User, session: Session, request: Request) -> TokenPair:
    """Open a server-side session and hand out its first token pair."""
    return session_service.open_session(
        session, user, ip=client_ip(request), user_agent=request.headers.get("user-agent")
    )


def _challenge(user: User, purpose: str) -> str:
    return create_mfa_challenge_token(
        user_id=user.id,
        organization_id=user.organization_id,
        role=user.role.value,
        purpose=purpose,  # type: ignore[arg-type]
    )


def _resolve_mfa_actor(
    session: Session,
    *,
    mfa_token: str | None,
    credentials: HTTPAuthorizationCredentials | None,
    allowed_purposes: tuple[str, ...],
) -> User:
    """Authenticate an MFA endpoint by challenge token or access token.

    A user whose role does not require MFA can enrol voluntarily while already
    signed in; a user who must enrol has no access token yet and arrives with
    the challenge token from `/login`.
    """

    if mfa_token:
        try:
            claims = decode_token(mfa_token, expected_type="mfa")
        except TokenError as error:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail=str(error)
            ) from error
        if claims.mfa_purpose not in allowed_purposes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This MFA token cannot be used for that operation.",
            )
        user = session.get(User, claims.user_id)
    elif credentials and credentials.credentials:
        try:
            claims = decode_token(credentials.credentials, expected_type="access")
        except TokenError as error:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail=str(error)
            ) from error
        user = session.get(User, claims.user_id)
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Provide an MFA challenge token or an access token.",
        )

    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated."
        )
    return user


def _policies():
    settings = get_settings()
    window = float(settings.login_failure_window_seconds)
    lockout = float(settings.login_lockout_seconds)
    return (
        ThrottlePolicy(settings.login_max_failures_per_account, window, lockout),
        ThrottlePolicy(settings.login_max_failures_per_ip, window, lockout),
        ThrottlePolicy(settings.mfa_max_failures_per_user, window, lockout),
    )


def _too_many(error: ThrottleLocked) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=(
            "Слишком много неудачных попыток. Повторите позже "
            f"(через {error.retry_after} с)."
        ),
        headers={"Retry-After": str(error.retry_after)},
    )


@router.post("/login", response_model=LoginResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    session: Session = Depends(get_session),
) -> LoginResponse:
    throttle = get_throttle()
    account_policy, ip_policy, _ = _policies()
    keys = [account_key(payload.email)]
    address = ip_key(client_ip(request))
    if address:
        keys.append(address)
    try:
        # Checked before the password: a locked key learns nothing more.
        for key in keys:
            throttle.check(key)
    except ThrottleLocked as error:
        raise _too_many(error) from error

    user = session.execute(
        select(User).where(User.email == payload.email)
    ).scalar_one_or_none()

    if user is None or not verify_password(payload.password, user.password_hash):
        # Unknown addresses count too, or the lockout would reveal which
        # accounts exist.
        throttle.fail(keys[0], account_policy)
        if address:
            throttle.fail(address, ip_policy)
        # Audit the attempt without recording which half was wrong, and answer
        # identically either way so the endpoint cannot enumerate accounts.
        audit.record(
            session,
            action=AuditAction.USER_LOGIN_FAILED,
            entity_type="user",
            entity_id=payload.email,
            organization_id=user.organization_id if user else None,
            actor_id=payload.email,
            actor_type=ActorType.USER,
            ip_address=client_ip(request),
        )
        session.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account is disabled.",
        )

    throttle.succeed(keys[0])

    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(payload.password)

    if user.mfa_enabled:
        session.commit()
        return LoginResponse(
            mfa=MfaChallenge.CODE_REQUIRED,
            mfa_token=_challenge(user, "verify"),
            detail="Enter the 6-digit code from your authenticator app.",
        )

    if role_requires_mfa(user.role):
        session.commit()
        return LoginResponse(
            mfa=MfaChallenge.ENROLLMENT_REQUIRED,
            mfa_token=_challenge(user, "enroll"),
            detail=(
                f"Role '{user.role.value}' requires multi-factor authentication. "
                "Enrol at /api/auth/mfa/enroll before continuing."
            ),
        )

    user.last_login_at = datetime.now(timezone.utc)
    audit.record(
        session,
        action=AuditAction.USER_LOGIN,
        entity_type="user",
        entity_id=str(user.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        ip_address=client_ip(request),
    )
    session.commit()
    return _signed_in(response, LoginResponse(mfa=MfaChallenge.COMPLETE, tokens=_issue_tokens(user, session, request)))


@router.post("/mfa/enroll", response_model=MfaEnrollResponse)
def mfa_enroll(
    payload: MfaEnrollRequest,
    request: Request,
    session: Session = Depends(get_session),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> MfaEnrollResponse:
    """Generate a TOTP secret and recovery codes. Does not enable MFA yet."""

    user = _resolve_mfa_actor(
        session,
        mfa_token=payload.mfa_token,
        credentials=credentials,
        allowed_purposes=("enroll",),
    )
    if user.mfa_enabled:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Двухфакторная аутентификация уже привязана. Войдите по коду "
                "восстановления или попросите администратора сбросить привязку."
            ),
        )

    enrollment = start_enrollment(email=user.email)
    # Stored immediately but inert: `mfa_enabled` stays false until a correct
    # code proves the authenticator was actually configured.
    user.mfa_secret = enrollment.secret
    user.mfa_recovery_hashes = hash_recovery_codes(enrollment.recovery_codes)
    user.mfa_last_counter = None
    session.commit()

    return MfaEnrollResponse(
        secret=enrollment.secret,
        provisioning_uri=enrollment.provisioning_uri,
        recovery_codes=list(enrollment.recovery_codes),
        detail=(
            "Scan the URI with an authenticator app, then confirm at "
            "/api/auth/mfa/activate. Store the recovery codes now — they are "
            "shown only once."
        ),
    )


@router.post(
    "/mfa/reset-self",
    response_model=MfaEnrollResponse,
    summary="Drop your own MFA enrolment and start over (local development only)",
)
def mfa_reset_self(
    payload: MfaEnrollRequest,
    request: Request,
    session: Session = Depends(get_session),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> MfaEnrollResponse:
    """Replace the caller's own TOTP secret, on the strength of the password.

    Disabled unless `HEMOSCAN_ALLOW_MFA_SELF_RESET` is set. That default is the
    whole point: a password alone must never be able to replace the second
    factor, or there is no second factor. Enabled locally so that losing a
    secret on a development machine is recoverable without a database edit.

    The reset is recorded in the audit log either way, so a deployment that
    turned this on by accident leaves evidence.
    """

    settings = get_settings()
    if not settings.allow_mfa_self_reset:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Самостоятельный сброс MFA отключён. Используйте код "
                "восстановления или обратитесь к администратору."
            ),
        )

    user = _resolve_mfa_actor(
        session,
        mfa_token=payload.mfa_token,
        credentials=credentials,
        allowed_purposes=("enroll", "verify"),
    )

    enrollment = start_enrollment(email=user.email)
    user.mfa_enabled = False
    user.mfa_secret = enrollment.secret
    user.mfa_recovery_hashes = hash_recovery_codes(enrollment.recovery_codes)
    user.mfa_last_counter = None

    audit.record(
        session,
        action=AuditAction.MFA_RESET,
        entity_type="user",
        entity_id=str(user.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        actor_type=ActorType.USER,
        ip_address=client_ip(request),
        payload={"self_service": True},
    )
    session.commit()

    return MfaEnrollResponse(
        secret=enrollment.secret,
        provisioning_uri=enrollment.provisioning_uri,
        recovery_codes=list(enrollment.recovery_codes),
        detail=(
            "Прежняя привязка удалена. Отсканируйте новый QR-код и подтвердите "
            "его шестизначным кодом. Сохраните коды восстановления."
        ),
        # The caller arrived with a token minted for "verify" — the account was
        # enrolled. It no longer is, so hand back a token for the step that now
        # applies. Without this the reset hands out a QR the client cannot
        # activate, which is a dead end rather than a recovery.
        mfa_token=_challenge(user, "enroll"),
    )


@router.post("/mfa/activate", response_model=LoginResponse)
def mfa_activate(
    payload: MfaActivateRequest,
    request: Request,
    response: Response,
    session: Session = Depends(get_session),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> LoginResponse:
    """Confirm the authenticator works, enable MFA and sign the user in."""

    user = _resolve_mfa_actor(
        session,
        mfa_token=payload.mfa_token,
        credentials=credentials,
        allowed_purposes=("enroll",),
    )
    if not user.mfa_secret:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Start enrolment at /api/auth/mfa/enroll first.",
        )

    try:
        counter = verify_totp(secret=user.mfa_secret, code=payload.code)
    except MfaError as error:
        audit.record(
            session,
            action=AuditAction.MFA_FAILED,
            entity_type="user",
            entity_id=str(user.id),
            organization_id=user.organization_id,
            actor_id=str(user.id),
            payload={"stage": "activate"},
            ip_address=client_ip(request),
        )
        session.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=str(error)
        ) from error

    user.mfa_enabled = True
    user.mfa_enrolled_at = datetime.now(timezone.utc)
    user.mfa_last_counter = counter
    user.last_login_at = datetime.now(timezone.utc)
    audit.record(
        session,
        action=AuditAction.MFA_ENROLLED,
        entity_type="user",
        entity_id=str(user.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        ip_address=client_ip(request),
    )
    session.commit()
    return _signed_in(response, LoginResponse(mfa=MfaChallenge.COMPLETE, tokens=_issue_tokens(user, session, request)))


@router.post("/mfa/verify", response_model=LoginResponse)
def mfa_verify(
    payload: MfaVerifyRequest,
    request: Request,
    response: Response,
    session: Session = Depends(get_session),
) -> LoginResponse:
    """Complete a login with a TOTP code or a single-use recovery code."""

    user = _resolve_mfa_actor(
        session,
        mfa_token=payload.mfa_token,
        credentials=None,
        allowed_purposes=("verify",),
    )
    if not user.mfa_enabled or not user.mfa_secret:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="MFA is not active."
        )
    if not payload.code and not payload.recovery_code:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either an authenticator code or a recovery code.",
        )

    throttle = get_throttle()
    _, _, mfa_policy = _policies()
    try:
        throttle.check(mfa_key(user.id))
    except ThrottleLocked as error:
        raise _too_many(error) from error

    used_recovery = False
    try:
        if payload.recovery_code:
            user.mfa_recovery_hashes = consume_recovery_code(
                code=payload.recovery_code,
                stored_hashes=list(user.mfa_recovery_hashes or []),
            )
            used_recovery = True
        else:
            user.mfa_last_counter = verify_totp(
                secret=user.mfa_secret,
                code=payload.code or "",
                last_counter=user.mfa_last_counter,
            )
    except MfaError as error:
        audit.record(
            session,
            action=AuditAction.MFA_FAILED,
            entity_type="user",
            entity_id=str(user.id),
            organization_id=user.organization_id,
            actor_id=str(user.id),
            payload={"stage": "verify", "recovery": bool(payload.recovery_code)},
            ip_address=client_ip(request),
        )
        session.commit()
        throttle.fail(mfa_key(user.id), mfa_policy)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=str(error)
        ) from error

    throttle.succeed(mfa_key(user.id))
    user.last_login_at = datetime.now(timezone.utc)
    audit.record(
        session,
        action=(
            AuditAction.MFA_RECOVERY_USED if used_recovery else AuditAction.MFA_VERIFIED
        ),
        entity_type="user",
        entity_id=str(user.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload=(
            {"remaining_recovery_codes": len(user.mfa_recovery_hashes or [])}
            if used_recovery
            else None
        ),
        ip_address=client_ip(request),
    )
    session.commit()
    return _signed_in(response, LoginResponse(mfa=MfaChallenge.COMPLETE, tokens=_issue_tokens(user, session, request)))


@router.post(
    "/mfa/reset/{user_id}",
    response_model=UserOut,
    summary="Clear a user's MFA enrolment (lost device)",
)
def mfa_reset(
    user_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_session),
    admin: User = Depends(require(Permission.USER_MANAGE)),
) -> UserOut:
    target = session.get(User, user_id)
    if target is None or target.organization_id != admin.organization_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    target.mfa_enabled = False
    target.mfa_secret = None
    target.mfa_recovery_hashes = None
    target.mfa_last_counter = None
    target.mfa_enrolled_at = None

    # Deliberately loud in the audit trail: clearing a second factor is the
    # single most useful step for an attacker who controls an admin account.
    audit.record(
        session,
        action=AuditAction.MFA_RESET,
        entity_type="user",
        entity_id=str(target.id),
        organization_id=admin.organization_id,
        actor_id=str(admin.id),
        payload={"target_email": target.email, "target_role": target.role.value},
        ip_address=client_ip(request),
    )
    session.commit()
    return _to_user_out(target)


@router.post("/refresh", response_model=TokenPair)
def refresh(
    request: Request,
    response: Response,
    payload: RefreshRequest | None = None,
    session: Session = Depends(get_session),
) -> TokenPair:
    presented = payload.refresh_token if payload and payload.refresh_token else None
    if presented is None:
        presented = request.cookies.get(REFRESH_COOKIE)
        if presented and request.headers.get(REFRESH_HEADER) != "1":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"A cookie refresh needs the {REFRESH_HEADER} header.",
            )
    if not presented:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated.")
    try:
        claims = decode_token(presented, expected_type="refresh")
    except TokenError as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=str(error)
        ) from error

    user = session.get(User, claims.user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated."
        )
    if user.organization_id != claims.organization_id or user.role.value != claims.role:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session claims are no longer current. Sign in again.",
        )
    # A refresh must not survive an MFA reset: the role now needs a factor the
    # user no longer has.
    if role_requires_mfa(user.role) and not user.mfa_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Multi-factor enrolment is required. Sign in again.",
        )
    try:
        pair = session_service.rotate(session, claims, user, ip=client_ip(request))
    except session_service.SessionError as error:
        raise HTTPException(status_code=error.status_code, detail=error.detail) from error
    _set_refresh_cookie(response, pair.refresh_token)
    return pair


def _current_sid(credentials: HTTPAuthorizationCredentials | None) -> str | None:
    if credentials is None:
        return None
    try:
        return decode_token(credentials.credentials, expected_type="access").sid
    except TokenError:
        return None


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> None:
    """End this session: its access and refresh tokens stop working at once."""
    _clear_refresh_cookie(response)
    sid = _current_sid(credentials)
    row = session_service.get_own(session, user, uuid.UUID(sid)) if sid else None
    if row is not None:
        session_service.revoke(session, row, reason="logout", actor_id=str(user.id), ip=client_ip(request),
                               action=AuditAction.USER_LOGOUT)
        session.commit()


@router.post("/logout-all")
def logout_all(
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
) -> dict:
    """Sign out everywhere — e.g. after losing a laptop."""
    _clear_refresh_cookie(response)
    count = session_service.revoke_all(session, user, reason="logout_all", ip=client_ip(request))
    session.commit()
    return {"revoked": count}


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> list[SessionOut]:
    sid = _current_sid(credentials)
    return [
        SessionOut(
            id=row.id,
            created_at=row.created_at,
            last_used_at=row.last_used_at,
            expires_at=row.expires_at,
            ip_address=row.ip_address,
            user_agent=row.user_agent,
            current=str(row.id) == sid,
        )
        for row in session_service.active_sessions(session, user)
    ]


@router.post("/sessions/{session_id}/revoke", status_code=status.HTTP_204_NO_CONTENT)
def revoke_session(
    session_id: uuid.UUID,
    request: Request,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
) -> None:
    row = session_service.get_own(session, user, session_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    session_service.revoke(session, row, reason="revoked_by_user", actor_id=str(user.id), ip=client_ip(request))
    session.commit()


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)) -> UserOut:
    return _to_user_out(user)


@router.get(
    "/users",
    response_model=list[UserOut],
    summary="List the users of the administrator's own organization",
)
def list_users(
    session: Session = Depends(get_session),
    admin: User = Depends(require(Permission.USER_MANAGE)),
) -> list[UserOut]:
    """Everyone in the caller's organization, and no one outside it.

    Scoped by `organization_id` rather than returning every row: an
    administrator of one laboratory has no business enumerating the staff of
    another tenant sharing the deployment.
    """

    users = (
        session.execute(
            select(User)
            .where(User.organization_id == admin.organization_id)
            .order_by(User.role, User.email)
        )
        .scalars()
        .all()
    )
    return [_to_user_out(user) for user in users]


@router.post(
    "/users",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
)
def create_user(
    payload: CreateUserRequest,
    session: Session = Depends(get_session),
    admin: User = Depends(require(Permission.USER_MANAGE)),
) -> UserOut:
    """Create a user inside the administrator's own organization."""

    existing = session.execute(
        select(User).where(
            User.organization_id == admin.organization_id,
            User.email == payload.email,
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists.",
        )

    try:
        password_hash = hash_password(payload.password)
    except WeakPasswordError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error

    user = User(
        organization_id=admin.organization_id,
        email=payload.email,
        full_name=payload.full_name,
        password_hash=password_hash,
        role=payload.role,
    )
    session.add(user)
    session.flush()
    audit.record(
        session,
        action=AuditAction.USER_CREATED,
        entity_type="user",
        entity_id=str(user.id),
        organization_id=admin.organization_id,
        actor_id=str(admin.id),
        payload={
            "created_role": user.role.value,
            "mfa_required": role_requires_mfa(user.role),
        },
    )
    session.commit()
    return _to_user_out(user)
