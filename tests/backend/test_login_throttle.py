"""Brute-force protection (audit S02): lockout without an account oracle."""

from __future__ import annotations

import pyotp

from hemoscan_backend.db.enums import UserRole
from hemoscan_backend.security.throttle import MemoryThrottle, ThrottleLocked, ThrottlePolicy

TEST_PASSWORD = "correct-horse-battery-staple"  # mirrors tests/backend/conftest.py


def _login(client, email, password):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def test_account_locks_after_repeated_failures_even_with_right_password(client, make_user):
    user = make_user(UserRole.LAB_TECH)
    for _ in range(5):
        assert _login(client, user.email, "wrong-password-123").status_code == 401
    locked = _login(client, user.email, TEST_PASSWORD)
    assert locked.status_code == 429
    assert int(locked.headers["Retry-After"]) > 0


def test_unknown_account_locks_identically(client):
    # Same responses for an address that does not exist: no enumeration.
    for _ in range(5):
        assert _login(client, "ghost@lab.test", "nope-nope-nope").status_code == 401
    assert _login(client, "ghost@lab.test", "nope-nope-nope").status_code == 429


def test_success_resets_the_account_counter(client, make_user):
    user = make_user(UserRole.LAB_TECH)
    for _ in range(4):
        _login(client, user.email, "wrong-password-123")
    assert _login(client, user.email, TEST_PASSWORD).status_code == 200
    for _ in range(4):
        assert _login(client, user.email, "wrong-password-123").status_code == 401
    assert _login(client, user.email, TEST_PASSWORD).status_code == 200


def test_one_address_cannot_spray_many_accounts(client, make_user, monkeypatch):
    from hemoscan_backend.config import get_settings

    monkeypatch.setattr(get_settings(), "login_max_failures_per_ip", 6)
    for index in range(6):
        _login(client, f"victim{index}@lab.test", "wrong-password-123")
    user = make_user(UserRole.LAB_TECH)
    assert _login(client, user.email, TEST_PASSWORD).status_code == 429


def test_mfa_codes_are_throttled(client, make_user, sign_in):
    user = make_user(UserRole.HEMATOLOGIST)
    enrolled = sign_in(user.email)  # enrols and activates MFA
    secret = enrolled["_secret"]
    challenge = _login(client, user.email, TEST_PASSWORD).json()
    assert challenge["mfa"] == "code_required"
    token = challenge["mfa_token"]
    for _ in range(5):
        response = client.post("/api/auth/mfa/verify", json={"mfa_token": token, "code": "000000"})
        assert response.status_code == 401
    good = pyotp.TOTP(secret, interval=30).now()
    blocked = client.post("/api/auth/mfa/verify", json={"mfa_token": token, "code": good})
    assert blocked.status_code == 429


def test_lock_expires():
    now = [1000.0]
    throttle = MemoryThrottle(clock=lambda: now[0])
    policy = ThrottlePolicy(max_failures=2, window_seconds=60, lockout_seconds=30)
    throttle.fail("k", policy)
    throttle.fail("k", policy)
    try:
        throttle.check("k")
        raise AssertionError("expected a lock")
    except ThrottleLocked as error:
        assert error.retry_after == 30
    now[0] += 31
    throttle.check("k")  # expired: no exception


def test_failures_outside_the_window_do_not_count():
    now = [0.0]
    throttle = MemoryThrottle(clock=lambda: now[0])
    policy = ThrottlePolicy(max_failures=3, window_seconds=10, lockout_seconds=60)
    throttle.fail("k", policy)
    throttle.fail("k", policy)
    now[0] += 11
    throttle.fail("k", policy)
    throttle.check("k")  # only one failure inside the window
