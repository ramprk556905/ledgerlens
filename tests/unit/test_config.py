"""Tests for application configuration loading."""

import importlib

from app import config as config_module


def test_settings_load_defaults(monkeypatch):
    """Settings should load with sensible defaults and env overrides."""
    monkeypatch.setenv("APP_NAME", "LedgerLensTest")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "25")

    importlib.reload(config_module)
    config_module.get_settings.cache_clear()
    settings = config_module.get_settings()

    assert settings.app_name == "LedgerLensTest"
    assert settings.max_upload_size_mb == 25
    assert settings.api_v1_prefix == "/api/v1"


def test_max_upload_size_bytes(monkeypatch):
    """The byte-size helper should convert megabytes correctly."""
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "10")

    importlib.reload(config_module)
    config_module.get_settings.cache_clear()
    settings = config_module.get_settings()

    assert settings.max_upload_size_bytes == 10 * 1024 * 1024


def test_default_search_weights_sum_to_one():
    """Default semantic and keyword weights should sum to 1.0."""
    config_module.get_settings.cache_clear()
    settings = config_module.get_settings()
    total = settings.semantic_search_weight + settings.keyword_search_weight
    assert abs(total - 1.0) < 1e-9
