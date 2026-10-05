"""A deployment flag must turn accidental development credentials into startup errors."""

import pytest
from pydantic import ValidationError

from hemoscan_backend.config import Settings


def test_production_rejects_development_secrets():
    with pytest.raises(ValidationError, match="non-default JWT secret"):
        Settings(_env_file=None, deployment_mode="production")


def test_production_rejects_password_only_mfa_reset():
    with pytest.raises(ValidationError, match="MFA self-reset"):
        Settings(
            _env_file=None,
            deployment_mode="production",
            jwt_secret="a" * 64,
            database_url="postgresql+psycopg://h:strong@db:5432/h",
            s3_secret_key="b" * 64,
            allow_mfa_self_reset=True,
        )


def _production_council_settings(**overrides):
    return Settings(
        _env_file=None,
        deployment_mode="production",
        jwt_secret="a" * 64,
        database_url="postgresql+psycopg://h:strong@db:5432/h",
        s3_secret_key="b" * 64,
        council_light_provider="ollama",
        council_light_model="example:cloud",
        council_specialist_provider="ollama",
        council_specialist_model="example:cloud",
        council_critical_provider="ollama",
        council_critical_model="example:cloud",
        **overrides,
    )


def test_production_council_requires_explicit_operator_enable(monkeypatch):
    from hemoscan_backend.council import client as council_client

    settings = _production_council_settings(council_production_enabled=False)
    monkeypatch.setattr(council_client, "get_settings", lambda: settings)
    assert settings.council_enabled is False
    with pytest.raises(council_client.CouncilUnavailable, match="политикой"):
        council_client.CouncilClient()


def test_operator_enable_still_requires_all_provider_credentials():
    settings = _production_council_settings(council_production_enabled=True)
    assert settings.council_enabled is True
    settings.council_critical_provider = "google"
    settings.google_api_key = ""
    assert settings.council_enabled is False
