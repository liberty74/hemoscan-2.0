"""Getting back in after losing the authenticator.

An enrolled account whose secret is gone has no route to the QR screen: the
server stores the secret and can never redisplay it. Self-service reset closes
that hole for local work — and the tests that matter most here are the ones
proving it stays shut by default.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.config import get_settings  # noqa: E402
from hemoscan_backend.db.enums import UserRole  # noqa: E402

from _credentials import TEST_PASSWORD  # noqa: E402  the one the fixtures hash


def _totp(secret: str) -> str:
    import pyotp

    return pyotp.TOTP(secret, interval=30).now()


@pytest.fixture
def self_reset_enabled(monkeypatch):
    """Turn the switch on for one test, and clear the cached settings."""
    monkeypatch.setenv("HEMOSCAN_ALLOW_MFA_SELF_RESET", "true")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def self_reset_disabled(monkeypatch):
    """Set it false rather than unsetting it.

    The project `.env` turns this on for local work, and pydantic-settings
    reads that file — so deleting the variable would leave the switch on and
    the test would quietly assert nothing.
    """
    monkeypatch.setenv("HEMOSCAN_ALLOW_MFA_SELF_RESET", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _password_challenge(client, email: str) -> dict:
    response = client.post(
        "/api/auth/login", json={"email": email, "password": TEST_PASSWORD}
    )
    assert response.status_code == 200, response.text
    return response.json()


class TestSelfResetIsOffByDefault:
    def test_a_password_alone_cannot_replace_the_second_factor(
        self, client, make_user, sign_in, self_reset_disabled
    ):
        """The setting's default is the security property, so it is tested.

        With self-reset on, anyone holding a stolen password could swap the
        authenticator for their own — which is the same as having no second
        factor at all.
        """
        user = make_user(UserRole.ADMIN, email="admin@lab.test")
        sign_in(user.email)  # enrols the account

        challenge = _password_challenge(client, user.email)
        assert challenge["mfa"] == "code_required"

        response = client.post(
            "/api/auth/mfa/reset-self", json={"mfa_token": challenge["mfa_token"]}
        )
        assert response.status_code == 403
        assert "отключён" in response.json()["detail"]

    def test_enrolling_over_an_active_binding_is_still_refused(
        self, client, make_user, sign_in, self_reset_disabled
    ):
        user = make_user(UserRole.ADMIN, email="admin@lab.test")
        sign_in(user.email)

        challenge = _password_challenge(client, user.email)
        response = client.post(
            "/api/auth/mfa/enroll", json={"mfa_token": challenge["mfa_token"]}
        )
        # Refused before it can mint anything. The exact code is 403 rather
        # than 409 because an enrolled account's challenge is issued for
        # "verify", and the enrol route does not accept that purpose at all —
        # the request never reaches the already-enrolled check.
        assert response.status_code >= 400
        assert "secret" not in response.json()


class TestSelfResetWhenEnabled:
    def test_a_lost_authenticator_can_be_replaced_and_used(
        self, client, make_user, sign_in, self_reset_enabled
    ):
        """The whole point: reset, scan, sign in — no database edit."""
        user = make_user(UserRole.ADMIN, email="admin@lab.test")
        sign_in(user.email)

        challenge = _password_challenge(client, user.email)
        assert challenge["mfa"] == "code_required"

        reset = client.post(
            "/api/auth/mfa/reset-self", json={"mfa_token": challenge["mfa_token"]}
        )
        assert reset.status_code == 200, reset.text
        body = reset.json()
        assert body["provisioning_uri"].startswith("otpauth://totp/")
        assert len(body["recovery_codes"]) == 10

        # The account stopped being enrolled, so the challenge had to change
        # purpose. Without a fresh token the reset hands out a QR the client
        # cannot activate — a dead end rather than a recovery.
        assert body["mfa_token"], "reset must return a token for the enrol step"

        activated = client.post(
            "/api/auth/mfa/activate",
            json={"mfa_token": body["mfa_token"], "code": _totp(body["secret"])},
        )
        assert activated.status_code == 200, activated.text
        assert activated.json()["tokens"]["access_token"]

    def test_the_old_authenticator_stops_working(
        self, client, make_user, sign_in, self_reset_enabled
    ):
        user = make_user(UserRole.ADMIN, email="admin@lab.test")
        session = sign_in(user.email)
        old_secret = session["_secret"]

        challenge = _password_challenge(client, user.email)
        client.post(
            "/api/auth/mfa/reset-self", json={"mfa_token": challenge["mfa_token"]}
        )

        # A replaced binding must genuinely be replaced: if the previous device
        # still worked, a "reset" after a device theft would change nothing.
        again = _password_challenge(client, user.email)
        response = client.post(
            "/api/auth/mfa/activate",
            json={"mfa_token": again["mfa_token"], "code": _totp(old_secret)},
        )
        assert response.status_code >= 400

    def test_a_wrong_password_never_gets_a_reset(
        self, client, make_user, self_reset_enabled
    ):
        make_user(UserRole.ADMIN, email="admin@lab.test")
        response = client.post(
            "/api/auth/login",
            json={"email": "admin@lab.test", "password": "not-the-password"},
        )
        assert response.status_code == 401

    def test_a_forged_token_is_refused(self, client, make_user, self_reset_enabled):
        make_user(UserRole.ADMIN, email="admin@lab.test")
        response = client.post(
            "/api/auth/mfa/reset-self", json={"mfa_token": "not-a-real-token"}
        )
        assert response.status_code >= 400
