"""Unit tests for production configuration validation."""

import pytest
from pydantic import ValidationError

from app.config import Settings


def _settings(**overrides) -> Settings:
    base = {
        "app_env": "production",
        "app_debug": False,
        "trusted_hosts": "api.example.com",
    }
    base.update(overrides)
    return Settings(**base)


def test_valid_production_settings() -> None:
    settings = _settings()
    assert settings.is_production is True


def test_production_debug_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(app_debug=True)


def test_production_empty_trusted_hosts_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(trusted_hosts="")


def test_production_wildcard_trusted_hosts_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(trusted_hosts="*")


def test_auth_enabled_without_keys_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(auth_enabled=True, api_keys="")


def test_auth_enabled_with_keys_ok() -> None:
    settings = _settings(auth_enabled=True, api_keys="key-one, key-two")
    assert settings.api_key_set == frozenset({"key-one", "key-two"})


def test_cors_wildcard_with_credentials_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(cors_enabled=True, cors_allow_credentials=True, cors_allowed_origins="*")


def test_invalid_rate_limit_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(rate_limit_requests=0)


def test_invalid_pool_size_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(database_pool_size=0)


def test_invalid_log_format_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(log_format="xml")


def test_invalid_environment_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(app_env="staging", app_debug=False, trusted_hosts="h")


def test_secrets_not_in_repr() -> None:
    settings = _settings(openai_api_key="sk-super-secret", api_keys="key-abc")
    text = repr(settings) + str(settings)
    assert "sk-super-secret" not in text
    assert "key-abc" not in text


def test_trusted_hosts_and_cors_list_helpers() -> None:
    settings = _settings(
        cors_enabled=True,
        cors_allowed_origins="https://a.example, https://b.example",
    )
    assert settings.trusted_hosts_list == ["api.example.com"]
    assert settings.cors_origins_list == ["https://a.example", "https://b.example"]
