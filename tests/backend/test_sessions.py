"""Server-side sessions: rotating refresh tokens, reuse detection, sign-out (audit S01)."""

from __future__ import annotations

import jwt
import pytest
from sqlalchemy import select

from hemoscan_backend.config import get_settings
from hemoscan_backend.db.enums import AuditAction, UserRole
from hemoscan_backend.db.models import AuditLogEntry, AuthSession
from hemoscan_backend.security import create_access_token, create_refresh_token
from hemoscan_backend.services import sessions as session_service

PASSWORD_USER = UserRole.LAB_TECH  # no MFA, so login returns tokens directly


def _claims(token: str) -> dict:
    return jwt.decode(token, get_settings().jwt_secret, algorithms=[get_settings().jwt_algorithm])


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def login(client, make_user, sign_in):
    def factory(email="tech@lab.test", role=PASSWORD_USER):
        user = make_user(role, email=email)
        return user, sign_in(user.email)["tokens"]

    return factory


def test_login_opens_a_session_and_both_tokens_carry_it(login, session_factory):
    user, tokens = login()
    sid_a, sid_r = _claims(tokens["access_token"])["sid"], _claims(tokens["refresh_token"])["sid"]
    assert sid_a == sid_r
    with session_factory() as db:
        row = db.get(AuthSession, __import__("uuid").UUID(sid_a))
        assert row is not None and row.user_id == user.id and row.revoked_at is None
        assert row.refresh_jti == _claims(tokens["refresh_token"])["jti"]


def test_refresh_rotates_and_the_new_pair_works(client, login):
    _, tokens = login()
    renewed = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert renewed.status_code == 200, renewed.text
    pair = renewed.json()
    assert pair["refresh_token"] != tokens["refresh_token"]
    assert client.get("/api/auth/me", headers=_bearer(pair["access_token"])).status_code == 200
    again = client.post("/api/auth/refresh", json={"refresh_token": pair["refresh_token"]})
    assert again.status_code == 200


def test_reusing_a_rotated_refresh_token_revokes_the_whole_session(client, login, session_factory, monkeypatch):
    monkeypatch.setattr(session_service, "REUSE_GRACE_SECONDS", 0)
    _, tokens = login()
    first = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).json()

    # An attacker replays the stolen, already-rotated token.
    replay = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert replay.status_code == 401
    assert "already used" in replay.json()["detail"]

    # The legitimate holder's newest tokens die with the session.
    assert client.post("/api/auth/refresh", json={"refresh_token": first["refresh_token"]}).status_code == 401
    assert client.get("/api/auth/me", headers=_bearer(first["access_token"])).status_code == 401

    with session_factory() as db:
        actions = db.execute(select(AuditLogEntry.action)).scalars().all()
    assert AuditAction.REFRESH_REUSE_DETECTED in actions


def test_two_tabs_refreshing_at_once_do_not_kill_the_session(client, login):
    _, tokens = login()
    first = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    late = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert first.status_code == 200
    assert late.status_code == 409          # no tokens handed out ...
    newest = first.json()
    assert client.get("/api/auth/me", headers=_bearer(newest["access_token"])).status_code == 200  # ... session alive


def test_logout_ends_access_and_refresh_immediately(client, login):
    _, tokens = login()
    assert client.post("/api/auth/logout", headers=_bearer(tokens["access_token"])).status_code == 204
    assert client.get("/api/auth/me", headers=_bearer(tokens["access_token"])).status_code == 401
    assert client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code == 401


def test_logout_everywhere_revokes_every_session_of_the_user(client, make_user, sign_in):
    user = make_user(PASSWORD_USER, email="multi@lab.test")
    a = sign_in(user.email)["tokens"]
    b = sign_in(user.email)["tokens"]
    listed = client.get("/api/auth/sessions", headers=_bearer(a["access_token"])).json()
    assert len(listed) == 2 and sum(s["current"] for s in listed) == 1
    revoked = client.post("/api/auth/logout-all", headers=_bearer(a["access_token"]))
    assert revoked.json() == {"revoked": 2}
    for pair in (a, b):
        assert client.get("/api/auth/me", headers=_bearer(pair["access_token"])).status_code == 401


def test_a_user_can_revoke_another_of_their_sessions_but_not_someone_elses(client, make_user, sign_in):
    me = make_user(PASSWORD_USER, email="me@lab.test")
    other = make_user(PASSWORD_USER, email="other@lab.test")
    mine_a = sign_in(me.email)["tokens"]
    mine_b = sign_in(me.email)["tokens"]
    theirs = sign_in(other.email)["tokens"]

    sid_b = _claims(mine_b["access_token"])["sid"]
    ok = client.post(f"/api/auth/sessions/{sid_b}/revoke", headers=_bearer(mine_a["access_token"]))
    assert ok.status_code == 204
    assert client.get("/api/auth/me", headers=_bearer(mine_b["access_token"])).status_code == 401
    assert client.get("/api/auth/me", headers=_bearer(mine_a["access_token"])).status_code == 200

    sid_other = _claims(theirs["access_token"])["sid"]
    denied = client.post(f"/api/auth/sessions/{sid_other}/revoke", headers=_bearer(mine_a["access_token"]))
    assert denied.status_code == 404
    assert client.get("/api/auth/me", headers=_bearer(theirs["access_token"])).status_code == 200


def test_a_refresh_token_without_a_session_is_refused(client, make_user):
    user = make_user(PASSWORD_USER, email="legacy@lab.test")
    legacy = create_refresh_token(user_id=user.id, organization_id=user.organization_id, role=user.role.value)
    response = client.post("/api/auth/refresh", json={"refresh_token": legacy})
    assert response.status_code == 401


def test_a_short_lived_access_token_without_a_session_still_works_until_it_expires(client, make_user):
    user = make_user(PASSWORD_USER, email="legacy2@lab.test")
    legacy = create_access_token(user_id=user.id, organization_id=user.organization_id, role=user.role.value)
    assert client.get("/api/auth/me", headers=_bearer(legacy)).status_code == 200


def test_the_mfa_login_path_opens_a_session_too(client, make_user, sign_in):
    user = make_user(UserRole.HEMATOLOGIST, email="doc@lab.test")
    tokens = sign_in(user.email)["tokens"]
    assert _claims(tokens["access_token"]).get("sid")
    assert client.post("/api/auth/logout", headers=_bearer(tokens["access_token"])).status_code == 204
    assert client.get("/api/auth/me", headers=_bearer(tokens["access_token"])).status_code == 401
