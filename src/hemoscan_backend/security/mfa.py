"""TOTP multi-factor authentication.

Required for every role that can adjudicate a model signal or administer the
platform (steps.md Этап 4: "MFA для врачей и админов"). A stolen password
must not be enough to dismiss a critical ALL-like alert.
"""

from __future__ import annotations

import hmac
import secrets
import time
from dataclasses import dataclass

import pyotp

from ..db.enums import UserRole
from .passwords import _hasher  # Argon2 instance, shared cost parameters

# Roles whose actions carry clinical or administrative weight.
MFA_REQUIRED_ROLES: frozenset[UserRole] = frozenset(
    {
        UserRole.HEMATOLOGIST,
        UserRole.LAB_DIRECTOR,
        UserRole.ADMIN,
    }
)

TOTP_INTERVAL_SECONDS = 30
# One step of tolerance each way, for clock drift between the phone and the
# server. Wider windows trade real security for convenience.
TOTP_VALID_WINDOW = 1

RECOVERY_CODE_COUNT = 10
RECOVERY_CODE_BYTES = 10

ISSUER_NAME = "HemoScan LabOS"


class MfaError(Exception):
    """Raised when an MFA operation cannot proceed."""


@dataclass(frozen=True)
class EnrollmentSecret:
    secret: str
    provisioning_uri: str
    recovery_codes: tuple[str, ...]


def role_requires_mfa(role: UserRole) -> bool:
    return role in MFA_REQUIRED_ROLES


def generate_secret() -> str:
    return pyotp.random_base32()


def provisioning_uri(*, secret: str, email: str) -> str:
    """`otpauth://` URI for Google Authenticator, Aegis, 1Password, etc.

    Returned as a URI rather than a rendered QR image so the frontend controls
    presentation and the secret never passes through an image encoder.
    """

    return pyotp.TOTP(secret, interval=TOTP_INTERVAL_SECONDS).provisioning_uri(
        name=email, issuer_name=ISSUER_NAME
    )


def generate_recovery_codes() -> tuple[str, ...]:
    """Human-transcribable single-use codes for a lost authenticator."""

    codes = []
    for _ in range(RECOVERY_CODE_COUNT):
        raw = secrets.token_hex(RECOVERY_CODE_BYTES).upper()
        codes.append(f"{raw[:5]}-{raw[5:10]}-{raw[10:15]}-{raw[15:20]}")
    return tuple(codes)


def hash_recovery_codes(codes: tuple[str, ...]) -> list[str]:
    """Store recovery codes the same way as passwords: hashed, never plain."""

    return [_hasher.hash(code) for code in codes]


def start_enrollment(*, email: str) -> EnrollmentSecret:
    secret = generate_secret()
    return EnrollmentSecret(
        secret=secret,
        provisioning_uri=provisioning_uri(secret=secret, email=email),
        recovery_codes=generate_recovery_codes(),
    )


def current_counter(*, at: float | None = None) -> int:
    return int((at if at is not None else time.time()) // TOTP_INTERVAL_SECONDS)


def verify_totp(
    *,
    secret: str,
    code: str,
    last_counter: int | None = None,
    at: float | None = None,
) -> int:
    """Validate a TOTP code and return the counter it belongs to.

    `last_counter` blocks replay: a code observed over someone's shoulder is
    otherwise valid for the rest of its 30-second window.
    """

    cleaned = code.strip().replace(" ", "")
    if not cleaned.isdigit() or len(cleaned) != 6:
        raise MfaError("Enter the 6-digit code from your authenticator app.")

    totp = pyotp.TOTP(secret, interval=TOTP_INTERVAL_SECONDS)
    now = at if at is not None else time.time()
    base = current_counter(at=now)

    for offset in range(-TOTP_VALID_WINDOW, TOTP_VALID_WINDOW + 1):
        counter = base + offset
        candidate = totp.generate_otp(counter)
        if hmac.compare_digest(candidate, cleaned):
            if last_counter is not None and counter <= last_counter:
                raise MfaError("This code has already been used. Wait for the next one.")
            return counter

    raise MfaError("Incorrect or expired code.")


def consume_recovery_code(*, code: str, stored_hashes: list[str]) -> list[str]:
    """Match a recovery code and return the remaining hashes.

    Raises `MfaError` when nothing matches. The matched entry is dropped, so
    each code works exactly once.
    """

    cleaned = code.strip().upper()
    if not cleaned:
        raise MfaError("Enter a recovery code.")

    for index, stored in enumerate(stored_hashes):
        try:
            _hasher.verify(stored, cleaned)
        except Exception:  # noqa: BLE001 - any verification failure means "no match"
            continue
        return [item for position, item in enumerate(stored_hashes) if position != index]

    raise MfaError("Incorrect or already used recovery code.")
