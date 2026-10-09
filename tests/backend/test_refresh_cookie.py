"""The refresh token as an HttpOnly cookie (audit S01): unreadable by page script, bound to this site."""

from __future__ import annotations

from _credentials import TEST_PASSWORD
from hemoscan_backend.db.enums import UserRole

COOKIE = "hemoscan_refresh"
HEADER = {"X-HemoScan-Refresh": "1"}


def _signed_in(client, make_user, sign_in, role=UserRole.LAB_TECH, email="tech@lab.test"):
    user = make_user(role, email=email)
    return sign_in(user.email)["tokens"]


def _set_cookie_header(response) -> str:
    return next(v for k, v in response.headers.multi_items() if k == "set-cookie" and v.startswith(COOKIE))


def test_login_sets_an_httponly_strict_cookie_scoped_to_auth(client, make_user):
    make_user(UserRole.LAB_TECH, email="tech@lab.test")
    response = client.post("/api/auth/login", json={"email": "tech@lab.test", "password": TEST_PASSWORD})
    assert response.status_code == 200, response.text
    header = _set_cookie_header(response).lower()
    assert "httponly" in header and "samesite=strict" in header and "path=/api/auth" in header
    assert response.json()["tokens"]["refresh_token"] in _set_cookie_header(response)


def test_the_cookie_alone_cannot_refresh_without_the_header(client, make_user, sign_in):
    _signed_in(client, make_user, sign_in)
    assert COOKIE in client.cookies
    assert client.post("/api/auth/refresh").status_code == 403


def test_cookie_refresh_rotates_the_cookie_and_the_new_access_works(client, make_user, sign_in):
    tokens = _signed_in(client, make_user, sign_in)
    before = client.cookies.get(COOKIE)
    renewed = client.post("/api/auth/refresh", headers=HEADER)
    assert renewed.status_code == 200, renewed.text
    pair = renewed.json()
    assert client.cookies.get(COOKIE) == pair["refresh_token"] != before
    assert pair["access_token"] != tokens["access_token"]
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {pair['access_token']}"})
    assert me.status_code == 200


def test_a_body_token_still_works_for_non_browser_clients(client, make_user, sign_in):
    tokens = _signed_in(client, make_user, sign_in)
    client.cookies.clear()
    renewed = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert renewed.status_code == 200


def test_no_cookie_and_no_body_is_not_authenticated(client):
    assert client.post("/api/auth/refresh", headers=HEADER).status_code == 401


def test_logout_clears_the_cookie(client, make_user, sign_in):
    tokens = _signed_in(client, make_user, sign_in)
    response = client.post("/api/auth/logout", headers={"Authorization": f"Bearer {tokens['access_token']}"})
    assert response.status_code == 204
    assert COOKIE not in client.cookies
