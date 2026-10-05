"""Identity changes and untrusted headers must not carry old authority."""

from starlette.requests import Request

from hemoscan_backend.api.deps import client_ip
from hemoscan_backend.db.enums import UserRole
from hemoscan_backend.db.models import User


def test_audit_ip_uses_peer_instead_of_untrusted_forwarded_header():
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/cases",
            "headers": [(b"x-forwarded-for", b"203.0.113.99")],
            "client": ("10.0.0.4", 50000),
        }
    )
    assert client_ip(request) == "10.0.0.4"


def test_role_change_invalidates_old_refresh_token(
    client, make_user, sign_in, session_factory
):
    user = make_user(UserRole.LAB_TECH, email="role-change@lab.test")
    refresh_token = sign_in(user.email)["tokens"]["refresh_token"]

    with session_factory() as db:
        stored = db.get(User, user.id)
        stored.role = UserRole.AUDITOR
        db.commit()

    response = client.post(
        "/api/auth/refresh", json={"refresh_token": refresh_token}
    )
    assert response.status_code == 401
