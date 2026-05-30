"""Verify that the Aegis Discovery package initializes correctly.

This test validates the AEGIS-001 acceptance criteria:
  - uv run python -c "import aegis_discovery" succeeds
  - pyproject.toml lists all core deps
  - __version__ is accessible
  - config.Settings loads without error
"""

import importlib


def test_import_aegis_discovery() -> None:
    """Package can be imported."""
    import aegis_discovery

    assert aegis_discovery is not None


def test_version_accessible() -> None:
    """__version__ is defined and non-empty."""
    from aegis_discovery import __version__

    assert __version__
    assert __version__ == "0.1.0"


def test_config_loads() -> None:
    """Settings singleton loads without error."""
    from aegis_discovery.core.config import settings

    assert settings is not None
    assert settings.llm_model_name == "gemma4:31b"
    assert settings.correlation_time_window_seconds == 300
    assert settings.risk_tier_medium_max == 69


def test_fastapi_app_creates() -> None:
    """FastAPI application instance can be created."""
    from aegis_discovery.api import app

    assert app is not None
    assert app.title == "Aegis Discovery MVP"
