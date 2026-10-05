"""Authentication, password storage and role-based access control."""

from .passwords import (
    MIN_PASSWORD_LENGTH,
    WeakPasswordError,
    hash_password,
    needs_rehash,
    verify_password,
)
from .mfa import (
    MFA_REQUIRED_ROLES,
    EnrollmentSecret,
    MfaError,
    consume_recovery_code,
    hash_recovery_codes,
    role_requires_mfa,
    start_enrollment,
    verify_totp,
)
from .rbac import (
    ROLE_PERMISSIONS,
    Permission,
    can_read_every_case,
    has_permission,
    permissions_for,
)
from .tokens import (
    MFA_CHALLENGE_MINUTES,
    TokenClaims,
    TokenError,
    create_access_token,
    create_mfa_challenge_token,
    create_refresh_token,
    decode_token,
)

__all__ = [
    "EnrollmentSecret",
    "MFA_CHALLENGE_MINUTES",
    "MFA_REQUIRED_ROLES",
    "MIN_PASSWORD_LENGTH",
    "MfaError",
    "Permission",
    "ROLE_PERMISSIONS",
    "TokenClaims",
    "TokenError",
    "WeakPasswordError",
    "can_read_every_case",
    "consume_recovery_code",
    "create_access_token",
    "create_mfa_challenge_token",
    "create_refresh_token",
    "decode_token",
    "has_permission",
    "hash_password",
    "hash_recovery_codes",
    "needs_rehash",
    "permissions_for",
    "role_requires_mfa",
    "start_enrollment",
    "verify_totp",
]
