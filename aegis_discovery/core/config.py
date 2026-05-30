"""Application configuration via pydantic-settings.

Reads environment variables and .env file for all configurable
parameters including LLM model settings, pipeline thresholds,
and PostgreSQL database configuration.

All magic numbers are extracted here so that no threshold, weight,
or cutoff is hardcoded in pipeline logic.  Every value can be
overridden via environment variables with the AEGIS_ prefix.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Aegis Discovery pipeline.

    All values can be overridden via environment variables or a .env file
    in the project root. Prefix environment variables with AEGIS_ (e.g.,
    AEGIS_LLM_MODEL_NAME=gpt-4o).
    """

    model_config = SettingsConfigDict(
        env_prefix="AEGIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM Configuration ──────────────────────────────────────────
    llm_model_name: str = "gemma4:31b"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 4096

    # ── Database Configuration ───────────────────────────────────────
    database_url: str = "postgresql+asyncpg://aegis:aegis@localhost:5432/aegis_discovery"
    database_echo: bool = False
    database_pool_size: int = 10
    database_max_overflow: int = 20
    store_backend: str = "memory"  # "memory" (default) or "postgres"

    # ── Correlation Thresholds ──────────────────────────────────────
    correlation_time_window_seconds: int = 300  # ±5 minutes
    correlation_confidence_threshold: float = 0.7
    correlation_nhi_weight: float = 1.0
    correlation_host_pid_weight: float = 0.85
    correlation_workload_weight: float = 0.80
    correlation_time_window_weight: float = 0.60
    correlation_multi_match_boost: float = 0.95
    correlation_conflict_penalty: float = 0.1

    # ── Risk Tier Thresholds (configurable) ────────────────────────
    # Scores in [0, risk_tier_low_max] → LOW
    # Scores in (risk_tier_low_max, risk_tier_medium_max] → MEDIUM
    # Scores in (risk_tier_medium_max, 100] → HIGH
    risk_tier_low_max: int = 39
    risk_tier_medium_max: int = 69

    # ── Risk Factor Weights (must sum to ~1.0 for a 0-100 score) ──
    # Composite score = scope*w1 + sensitivity*w2 + autonomy*w3 + drift*w4
    # Each factor is scored 0-25, and weights distribute the 0-100 range.
    # Default: equal weights → (25+25+25+25) * 1.0 = 100 max
    risk_weight_scope: float = 1.0
    risk_weight_sensitivity: float = 1.0
    risk_weight_autonomy: float = 1.0
    risk_weight_drift: float = 1.0

    # ── Risk Rule Score Contributions ──────────────────────────────
    # Points each rule contributes toward the composite score via drift.
    risk_phi_external_llm_score: int = 30
    risk_no_aegis_sdk_score: int = 20
    risk_unexpected_tool_use_score: int = 25

    # ── Classification Thresholds ──────────────────────────────────
    confidence_threshold: float = 0.6
    classification_unknown_confidence: float = 0.0
    classification_ambiguous_confidence: float = 0.40

    # ── Unexpected Tool Use Time Window ────────────────────────────
    unexpected_tool_use_window_hours: int = 24

    # ── Batch / Pipeline ────────────────────────────────────────────
    batch_max_events: int = 100

    # ── API Server ──────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False


# Module-level singleton — imported everywhere else as:
#   from aegis_discovery.core.config import settings
settings = Settings()
